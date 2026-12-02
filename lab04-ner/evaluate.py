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
    reason = f" ({', '.join(details)})" if details else ""
    spans = list(map(tuple, row["entities"]))
    if actual:
        spans.append(actual)
    anchor = (expected or actual)[0]
    excerpt = mask(row["text"], spans)
    if len(excerpt) > 320:
        excerpt = "… " + excerpt[-240:] if anchor > 200 else excerpt[:240] + " …"
    excerpt = excerpt.replace("\n", " ↵ ")
    return (f"- **{model}, {row['id']} — {kind}**{reason}. "
            f"Эталон: `{expected}`, прогноз: `{actual}`. {excerpt}")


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
    lines = [
        "# Лабораторная №4. Обезличивание медицинских текстов",
        "",
        "Задача состоит в восстановлении типа и символьных границ сущностей. "
        "Положение начала включается, положение конца исключается. "
        "TP требует полного совпадения типа и обеих границ. Остальные эталоны считаются FN, "
        "остальные предсказания — FP.",
        "",
        "Корпус содержит 192 придуманные записи, включая 48 отрицательных и 144 примера "
        "каждого класса. Группы синтетических пациентов распределены в пропорции 32/8/8 "
        "между обучением, валидацией и тестированием. Обе модели используют одинаковый тест "
        "из 32 записей. Правила оценены отдельно на трёх поддерживаемых классах.",
        "",
        "BIO-разметка берётся с первого подтокена каждого слова. Остальные подтокены, "
        "специальные токены и дополнение игнорируются при вычислении потерь и token accuracy. "
        "Границы сущностей восстанавливаются по позициям исходных слов. "
        "При обрезании тестовых записей невидимые сущности входят в FN.",
        "",
        "## Сводка",
        "",
        "| Метод | Усреднение | Precision | Recall | F1 | 95% ДИ micro F1 | Token accuracy |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for name, (metrics, interval, _, _) in assessments.items():
        extra = f"{experiments[name]['token_accuracy']:.4f}" if name in experiments else "—"
        lines += [f"| {name} | micro | {show(metrics['micro'])} | "
                  f"[{interval[0]:.4f}; {interval[1]:.4f}] | {extra} |",
                  f"| {name} | macro | {show(metrics['macro'])} | — | — |"]
    lines += ["", "Интервал получен по 1000 повторным выборкам тестовых групп с возвращением.",
              "", "Сравнение на общем множестве классов (почта, телефон и идентификатор).",
              "", "| Метод | Micro precision | Micro recall | Micro F1 |",
              "|---|---:|---:|---:|",
              f"| rules | {show(assessments['rules'][0]['micro'])} |"]
    for name, result in experiments.items():
        metrics = assess(rows, name, result, tuple(RULES))[0]
        lines.append(f"| {name} | {show(metrics['micro'])} |")
    lines += [
              "", "## Поклассовая оценка", "",
              "| Метод | Класс | Precision | Recall | F1 | FN |",
              "|---|---|---:|---:|---:|---:|"]
    for name, (metrics, _, _, _) in assessments.items():
        for label in LABELS:
            if label in metrics["classes"]:
                row = metrics["classes"][label]
                lines.append(f"| {name} | {label} | {show(row)} | {row['missed']} |")
            else:
                lines.append(f"| {name} | {label} | — | — | — | — |")
    for name, (metrics, _, confusion, examples) in assessments.items():
        labels = [*metrics["classes"], "∅"]
        lines += ["", f"## Матрица ошибок {name}", "",
                  "Строки обозначают эталон, столбцы — прогноз. Знак ∅ означает отсутствие "
                  "пары. Неточные предсказания сопоставлены по наибольшему пересечению. "
                  f"Ошибок границ: {sum(item[1] == 'границы' for item in examples)}.", "",
                  "| Эталон / прогноз | " + " | ".join(labels) + " |",
                  "|---|" + "---:|" * len(labels)]
        for label in labels:
            lines.append(f"| {label} | " + " | ".join(str(confusion[label, other])
                                                        for other in labels) + " |")
    lines += ["", "## Галерея обезличенных ошибок", "", *choose_examples(assessments, experiments),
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
            lines.append(f"| {name} | {row['epoch']} | {row['train_loss']:.4f} | "
                         f"{row['validation_entity_micro_f1']:.4f} |")
    for name, result in experiments.items():
        environment = ", ".join(f"{key} {value}" for key, value in result["environment"].items())
        lines.append("")
        lines.append(f"- {name}: эпоха {result['selected_epoch']}, {result['seconds']:.1f} с. "
                     f"Окружение: {environment}.")
    corpus = Path("data/corpus.jsonl")
    if corpus.exists():
        lines += ["", f"SHA-256 корпуса: `{hashlib.sha256(corpus.read_bytes()).hexdigest()}`."]
    if source_commit:
        lines += ["", f"Коммит кода и конфигурации эксперимента: `{source_commit}`."]
    scibert = assessments["scibert"][0]
    rubert = assessments["rubert"][0]
    lines += ["", "## Выводы и ограничения", "",
              f"По восьми классам micro F1 составил {scibert['micro']['f1']:.4f} у SciBERT "
              f"и {rubert['micro']['f1']:.4f} у RuBERT. "
              f"SciBERT пропустил {scibert['classes']['ИДЕНТИФИКАТОР']['missed']} идентификаторов "
              f"и {scibert['classes']['ТЕЛЕФОН']['missed']} телефонов, RuBERT — "
              f"{rubert['classes']['ИДЕНТИФИКАТОР']['missed']} идентификаторов и "
              f"{rubert['classes']['ТЕЛЕФОН']['missed']} телефонов. Правила дали ноль пропусков "
              "почты и телефона, а все восемь пропущенных ими идентификаторов имеют формат SIM.",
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
