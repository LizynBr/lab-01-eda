import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from corpus import LABELS, SEED, build, clinical_probes
from ner import RULES, counts, mask, rules, summarize


def classify(gold, predicted):
    remaining = set(predicted) - set(gold)
    confusion = Counter()
    errors = []
    for start, end, label in sorted(gold):
        if (start, end, label) in predicted:
            confusion[label, label] += 1
            continue
        candidates = [span for span in remaining if max(span[0], start) < min(span[1], end)]
        if not candidates:
            confusion[label, "∅"] += 1
            errors.append(("пропуск", (start, end, label), None))
            continue
        matched = min(candidates, key=lambda span: (
            -(min(span[1], end) - max(span[0], start)), span[2] != label, span
        ))
        remaining.remove(matched)
        confusion[label, matched[2]] += 1
        if matched[2] != label:
            errors.append(("тип", (start, end, label), matched))
        if matched[:2] != (start, end):
            errors.append(("границы", (start, end, label), matched))
    for span in sorted(remaining):
        confusion["∅", span[2]] += 1
        errors.append(("ложное срабатывание", None, span))
    return confusion, errors


def assess(rows, name, result, labels=LABELS):
    by_group = defaultdict(Counter)
    confusion = Counter()
    examples = []
    for row in rows:
        expected = list(map(tuple, row["entities"]))
        if name == "rules":
            predicted = rules(row["text"])
            truncated = False
            split_words = []
        else:
            prediction = result["predictions"][row["id"]]
            predicted = list(map(tuple, prediction["spans"]))
            truncated = prediction["truncated"]
            split_words = prediction["split_words"]
        gold_for_metrics = [span for span in expected if span[2] in labels]
        predicted = [span for span in predicted if span[2] in labels]
        by_group[row["group"]].update(counts(gold_for_metrics, predicted))
        matrix, errors = classify(gold_for_metrics, predicted)
        confusion.update(matrix)
        for error, gold, actual in errors:
            split = any((gold or actual)[0] <= start and end <= (gold or actual)[1]
                        for start, end in split_words)
            examples.append((row, error, gold, actual, truncated, split))
    groups = list(by_group.values())
    rng = random.Random(SEED)
    samples = sorted(summarize(rng.choices(groups, k=len(groups)), labels)["micro"]["f1"]
                     for _ in range(1000))
    return summarize(groups, labels), (samples[25], samples[974]), confusion, examples


def show(scores):
    return " | ".join(f"{scores[key]:.4f}" for key in ("precision", "recall", "f1"))


METHOD_NAMES = {"rules": "Правила", "scibert": "SciBERT", "rubert": "RuBERT"}


def gallery_line(model, example):
    row, kind, expected, actual, truncated, split = example
    details = []
    if row["id"].startswith("probe-"):
        details.append("диагностическая запись вне итоговой выборки")
    if truncated:
        details.append("текст обрезан по контекстному окну")
    if split:
        details.append("фрагмент включает слово, разбитое на подтокены")
    if not row["entities"]:
        start, end, _ = actual
        fragment = row["text"][start:end]
        if any(character.isdigit() for character in fragment):
            details.append("ложное срабатывание на неоднозначном числе")
        elif any(character.isalpha() for character in fragment):
            details.append("ложное срабатывание на клинической фразе")
    if expected and actual and expected[:2] != actual[:2]:
        details.append("точное совпадение не засчитано из-за смещения границ")
    if kind == "тип":
        details.append("совпадение по пересечению не исправляет ошибку типа")
    rule_spans = rules(row["text"])
    if model != "rules" and expected in rule_spans and expected != actual:
        details.append("правило нашло эталонный диапазон, модель его не восстановила")
    if model == "rules" and expected and "SIM-" in row["text"][expected[0]:expected[1]]:
        details.append("вариант SIM не входит в шаблон полиса DEMO")
    spans = list(map(tuple, row["entities"]))
    if actual:
        spans.append(actual)
    anchor = (expected or actual)[0]
    excerpt = mask(row["text"], spans)
    if len(excerpt) > 320:
        excerpt = "… " + excerpt[-240:] if anchor > 200 else excerpt[:240] + " …"
    excerpt = excerpt.replace("\n", " ↵ ")
    expected_display = f"`{expected[2]} [{expected[0]}, {expected[1]})`" if expected else "—"
    actual_display = f"`{actual[2]} [{actual[0]}, {actual[1]})`" if actual else "—"
    reason = ", ".join(details)
    if reason:
        reason = "<br>\n  " + reason[0].upper() + reason[1:] + "."
    return (f"- **{METHOD_NAMES[model]}, `{row['id']}` — {kind}**<br>\n"
            f"  Эталон {expected_display} · прогноз {actual_display}{reason}\n\n"
            f"  > {excerpt}")


def choose_examples(assessments, experiments):
    choices = [(name, item) for name, result in assessments.items() for item in result[3]]
    for name, result in experiments.items():
        for row in clinical_probes():
            probe = result.get("probe_predictions", {}).get(row["id"])
            if probe is None:
                continue
            for span in probe["spans"]:
                choices.append((name, (row, "ложное срабатывание", None,
                                       tuple(span), probe["truncated"], False)))
    predicates = (
        lambda name, item: item[4],
        lambda name, item: item[1] == "тип",
        lambda name, item: item[1] == "границы",
        lambda name, item: item[2] and item[2][2] == "ИМЯ" and item[5] and not item[4],
        lambda name, item: item[1] == "ложное срабатывание" and not item[0]["entities"]
        and any(c.isdigit() for c in item[0]["text"][item[3][0]:item[3][1]]),
        lambda name, item: item[1] == "ложное срабатывание" and not item[0]["entities"]
        and any(c.isalpha() for c in item[0]["text"][item[3][0]:item[3][1]])
        and not any(c.isdigit() for c in item[0]["text"][item[3][0]:item[3][1]]),
        lambda name, item: name != "rules" and item[2] in rules(item[0]["text"]),
        lambda name, item: item[1] == "пропуск",
    )
    selected = []
    used = set()
    def select(matches, limit):
        for name, item in choices:
            if len(selected) >= limit:
                return
            if item[0]["id"] in used or not matches(name, item):
                continue
            selected.append(gallery_line(name, item))
            used.add(item[0]["id"])

    for matches in predicates:
        select(matches, len(selected) + 1)
    select(lambda name, item: name == "rubert", min(12, len(selected) + 3))
    select(lambda name, item: True, 12)
    return selected


def report(assessments, experiments, rows, source_commit):
    demo = "Связь: case-demo@example.invalid. Полис DEMO-000000."
    scibert = assessments["scibert"][0]
    rubert = assessments["rubert"][0]
    shared = {"rules": assessments["rules"][0]["micro"]}
    shared.update({name: assess(rows, name, result, tuple(RULES))[0]["micro"]
                   for name, result in experiments.items()})
    lines = [
        "# Лабораторная № 4. Обезличивание медицинских текстов",
        "",
        "> **Главный результат.** По восьми классам micro F1 RuBERT составил "
        f"**{rubert['micro']['f1']:.4f}**, SciBERT — **{scibert['micro']['f1']:.4f}**. "
        "Обе модели оценивались на одном синтетическом тесте.",
        "",
        "[Данные и метод](#данные-и-метод) · [Результаты](#результаты) · "
        "[Разбор ошибок](#разбор-ошибок) · [Воспроизводимость](#воспроизводимость)",
        "",
        "## Данные и метод",
        "",
        "Задача — найти фрагменты с персональными сведениями, определить их тип и "
        "заменить их маркерами. Корпус содержит **192 придуманные записи**, из них 48 "
        "без сущностей. На каждый из восьми классов приходится 144 примера. "
        "Реальные записи и идентификаторы не использовались.",
        "",
        "| Раздел | Синтетические пациенты | Записи |",
        "|---|---:|---:|",
        "| Обучение | 32 | 128 |",
        "| Валидация | 8 | 32 |",
        "| Тест | 8 | 32 |",
        "",
        "Варианты записи одного пациента принадлежат одному разделу. В SciBERT "
        "обучался классификатор токенов. В RuBERT также дообучались два последних "
        "блока энкодера. Правила охватывают телефон, почту и один формат идентификатора.",
        "",
        "В BIO-разметке `B` обозначает начало сущности, `I` — продолжение, "
        "`O` — токен вне сущности. Оценивается первый подтокен каждого слова. "
        "Остальные подтокены, специальные токены и заполнение получают метку `−100` "
        "и исключаются из потерь и токенной точности. Границы берутся из исходного текста. "
        "Сущности за пределами контекстного окна учитываются как пропуски.",
        "",
        "## Результаты",
        "",
        "### Сравнение на трёх общих классах",
        "",
        "Почта, телефон и идентификатор входят в область оценки всех трёх методов.",
        "",
        "| Метод | Точность | Полнота | Micro F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, metrics in shared.items():
        lines.append(f"| {METHOD_NAMES[name]} | {show(metrics)} |")
    lines += [
        "",
        "### Оценка в пределах возможностей каждого метода",
        "",
        "Для правил учтены три класса, для моделей — все восемь. Совпадение засчитывается, "
        "когда верны тип сущности, её начало и конец. **Точность** — доля верных среди "
        "предсказанных сущностей. **Полнота** — доля найденных среди эталонных. "
        "**F1** — гармоническое среднее точности и полноты. Micro объединяет "
        "сущности всех классов, macro даёт одинаковый вес каждому классу.",
        "",
        "| Метод | Классы | Усреднение | Точность | Полнота | F1 | 95% ДИ для micro F1 | Токенная точность |",
        "|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for name, (metrics, interval, _, _) in assessments.items():
        extra = f"{experiments[name]['token_accuracy']:.4f}" if name in experiments else "—"
        method, size = METHOD_NAMES[name], len(metrics["classes"])
        lines += [f"| {method} | {size} | micro | {show(metrics['micro'])} | "
                  f"{interval[0]:.4f}–{interval[1]:.4f} | {extra} |",
                  f"| {method} | {size} | macro | {show(metrics['macro'])} | — | — |"]
    lines += ["", "95%-й доверительный интервал рассчитан по 1000 повторным выборкам "
              "тестовых групп с возвращением. Токенная точность приведена для справки.",
              "", "### Где остаются пропуски", "",
              "В тесте по 24 эталонные сущности каждого класса. **FN** — число сущностей, "
              "для которых нет точного совпадения, включая ошибки типа и границ. "
              "Прочерк означает, что класс вне области правил.", "",
              "| Класс | Правила, FN | SciBERT, FN | RuBERT, FN |",
              "|---|---:|---:|---:|"]
    for label in LABELS:
        values = [str(result[0]["classes"].get(label, {}).get("missed", "—"))
                  for result in assessments.values()]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines += [
        "", "<details>", "<summary>Полные поклассовые метрики</summary>", "",
        "| Метод | Класс | Точность | Полнота | F1 | FN |",
        "|---|---|---:|---:|---:|---:|"]
    for name, (metrics, _, _, _) in assessments.items():
        for label, row in metrics["classes"].items():
            lines.append(f"| {METHOD_NAMES[name]} | {label} | {show(row)} | {row['missed']} |")
    lines += ["", "</details>", "", "## Разбор ошибок", "",
              "В матрицах строки — эталонные типы, столбцы — предсказанные. "
              "Неточные пары сопоставлены по наибольшему пересечению. Поэтому диагональ "
              "может включать правильный тип с ошибочными границами. ∅ означает отсутствие пары."]
    for name, (metrics, _, confusion, examples) in assessments.items():
        labels = [*metrics["classes"], "∅"]
        boundary_errors = sum(item[1] == "границы" for item in examples)
        lines += ["", "<details>",
                  f"<summary>Матрица ошибок · {METHOD_NAMES[name]} "
                  f"· ошибок границ {boundary_errors}</summary>", "",
                  "| Эталон / прогноз | " + " | ".join(labels) + " |",
                  "|---|" + "---:|" * len(labels)]
        for label in labels:
            lines.append(f"| {label} | " + " | ".join(str(confusion[label, other])
                                                        for other in labels) + " |")
        lines += ["", "</details>"]
    lines += ["", "### 12 обезличенных примеров", "",
              "Диапазоны указаны как `[начало, конец)` в символах исходного текста. "
              "Прочерк обозначает отсутствие сущности. Фрагменты ниже замаскированы.",
              "", "\n\n".join(choose_examples(assessments, experiments)),
              "", "## Пример маскирования", "",
              f"- До замены: `{demo}`",
              f"- После замены: `{mask(demo, rules(demo))}`",
              "", "## Воспроизводимость", "",
              "Контрольные точки, параметры AdamW, seed и длина окна указаны "
              "в [конфигурации](../configs/models.json). Выбрана эпоха с максимальным "
              "micro F1 на валидации. При равенстве сохраняется первая. "
              "Запуск описан в [README](../README.md).",
              "", "Оборудование: Intel Core Ultra 5 125H, CPU, 6 потоков PyTorch.",
              "", "| Модель | Эпоха | Потеря обучения | Micro F1 валидации |",
              "|---|---:|---:|---:|"]
    for name, result in experiments.items():
        for row in result["log"]:
            epoch = f"**{row['epoch']}**" if row["epoch"] == result["selected_epoch"] else row["epoch"]
            lines.append(f"| {METHOD_NAMES[name]} | {epoch} | {row['train_loss']:.4f} | "
                         f"{row['validation_entity_micro_f1']:.4f} |")
    for name, result in experiments.items():
        environment = ", ".join(f"{key} {value}" for key, value in result["environment"].items())
        lines.append("")
        lines.append(f"- {METHOD_NAMES[name]} выбрал эпоху {result['selected_epoch']}. "
                     f"Запуск занял {result['seconds']:.1f} с. "
                     f"Окружение: {environment}.")
    corpus = Path("data/corpus.jsonl")
    if corpus.exists():
        lines += ["", f"SHA-256 корпуса: `{hashlib.sha256(corpus.read_bytes()).hexdigest()}`."]
    if source_commit:
        lines += ["", f"Коммит кода и конфигурации эксперимента: `{source_commit}`."]
    lines += ["", "## Выводы и ограничения", "",
              "RuBERT точнее восстановил русскоязычные сущности в этом эксперименте. "
              "Его наиболее сложным классом оказалось имя. Длинные записи выявили "
              "ограничение общего для моделей окна в 128 подтокенов. Правила нашли всю "
              "почту и телефоны, а восемь пропусков идентификаторов пришлись на формат `SIM`.",
              "",
              "SciBERT обучен на англоязычных научных текстах. Русские слова могут "
              "распадаться на несколько фрагментов или превращаться в неизвестный токен. "
              "RuBERT лучше соответствует языку, но также не обучался на клиническом корпусе "
              "в рамках этой работы. Метрики описывают работу на учебных шаблонах. Даже "
              "точная разметка восьми классов оставляет косвенные признаки и редкие сочетания "
              "событий. Разбор ограничений и отказа приведён в [паспортах](model-and-threats.md)."]
    Path("reports/lab04-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    rows = [row for row in build() if row["split"] == "test"]
    assessments = {"rules": assess(rows, "rules", None, tuple(RULES))}
    if args.rules_only:
        print(json.dumps(assessments["rules"][0], ensure_ascii=False, indent=2))
    else:
        experiments = {name: json.loads(Path(f"runs/{name}.json").read_text(encoding="utf-8"))
                       for name in ("scibert", "rubert")}
        assessments.update({name: assess(rows, name, result) for name, result in experiments.items()})
        report(assessments, experiments, rows, args.source_commit)
