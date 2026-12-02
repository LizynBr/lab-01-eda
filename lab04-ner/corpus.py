import json
import random
import re
from pathlib import Path
from string import Formatter

LABELS = ("ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР",
          "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ")
SEED = 42
TOKEN = re.compile(r"\w+|[^\w\s]")

TEMPLATES = (
    "Пациент {0}, {7}. Приём {1} в {6}, {5}. Связь {2}, {3}. {4}.",
    "Регистрация {1}: {0} ({7}), {4}. Адрес: {5}. Направление: {6}. {3}; {2}.",
    "{6}, {5}\n{1}\n{0}, {7}\n{2}\n{3}\n{4}\nЖалоб нет.",
    "Выписка {1}. Возраст: {7}. Наблюдается {0}. Пункт {5}, {6}. Контакты {2} и {3}. {4}.",
    "Данные: {4}, {0}, {7}. Осмотр {1}. Территория {5}. Учреждение {6}. {3} / {2}.",
    "{0} — {7}; обращение {1}. Принимает {6} в {5}. Для связи {2} или {3}. {4}.",
)

NEGATIVES = (
    "Раствор 0,9 %. Пульс {0} уд/мин. Температура в норме.",
    "Шкала боли: {0} из 100. Выполнена ангиография.",
    "Давление 120/80. Через {0} минут повторить измерение.",
    "Концентрация {0} мг/л. Рекомендовано наблюдение.",
)
SURNAMES = ("Учебнов", "Примерова", "Макетова-Схемина", "Образцов",
            "Черновикова", "Шаблонцев", "Условникова", "Пробнов")
GIVEN_NAMES = ("Тестим", "Вымышлен", "Заготова", "Демон", "Эскизия", "Схемир")
PROBE_TEXTS = (
    "Для контроля выполнена проба Макетова-Схемина.",
    "При обследовании проверен рефлекс Шаблонцева.",
    "После ангиографии измерили пульс.",
    "По шкале боли 87 из 100. Повторить измерение через 21 минуту.",
)


def build():
    rng = random.Random(SEED)
    groups = list(range(48))
    rng.shuffle(groups)
    records = []
    for index, group in enumerate(groups):
        split = "train" if index < 32 else "validation" if index < 40 else "test"
        surname = SURNAMES[group % len(SURNAMES)]
        given = GIVEN_NAMES[group // len(SURNAMES)]
        initial = given[0]
        for variant in range(3):
            name = (f"{surname} {given} Макетович", f"{surname} {initial}. М.",
                    f"{initial}.\nМ. {surname}")[variant]
            date = (f"{group % 28 + 1:02d}.03.2026", f"2026-04-{group % 28 + 1:02d}",
                    f"{group % 28 + 1} мая 2026 г.")[variant]
            phone = (f"+1 202 555 {100 + group:04d}", f"+1 (202) 555-{100 + group:04d}",
                     f"202-555-{100 + group:04d}")[variant]
            email = f"case-{group:03d}@example.invalid"
            identifier = (f"полис DEMO-{group:06d}", f"код: SIM-{group:06d}",
                          f"полис\nDEMO-{group:06d}")[variant]
            place = ("пос. Макетный", "в Учебнограде", "из Тестово-Северного")[variant]
            organization = ("ГБУЗ «Учебная больница»", "ГБУЗ «Макетный центр»",
                            "НИИ «Синтетика»")[variant]
            age = f"{rng.randint(21, 95)} лет"
            values = (name, date, phone, email, identifier, place, organization, age)
            template = TEMPLATES[(group + variant) % len(TEMPLATES)]
            text = "Проведена ангиография. " * 70 if group % 8 == 0 and variant == 2 else ""
            entities = []
            for literal, field, _, _ in Formatter().parse(template):
                text += literal
                if field is not None:
                    value = values[int(field)]
                    entities.append([len(text), len(text) + len(value), LABELS[int(field)]])
                    text += value
            records.append(dict(id=f"{group}-{variant}", group=group, split=split,
                                text=text, entities=entities))
        negative = NEGATIVES[group % len(NEGATIVES)].format(group + 31)
        if group % 8 == 0:
            negative = " ".join([negative] * 24)
        records.append(dict(id=f"{group}-neg", group=group, split=split,
                            text=negative, entities=[]))
    for row in records:
        words, offsets, tags = tokenize(row["text"], row["entities"])
        row.update(words=words, offsets=offsets, tags=tags)
    return records


def tokenize(text, entities):
    last_end = 0
    for start, end, label in entities:
        if not (last_end <= start < end <= len(text) and label in LABELS):
            raise ValueError(f"Недопустимый диапазон: {(start, end, label)}")
        last_end = end
    matches = list(TOKEN.finditer(text))
    offsets = [list(match.span()) for match in matches]
    starts = {start: i for i, (start, _) in enumerate(offsets)}
    ends = {end: i for i, (_, end) in enumerate(offsets)}
    tags = ["O"] * len(matches)
    for start, end, label in entities:
        if start not in starts or end not in ends:
            raise ValueError("Граница сущности проходит внутри токена")
        first, last = starts[start], ends[end]
        tags[first] = f"B-{label}"
        tags[first + 1:last + 1] = [f"I-{label}"] * (last - first)
    return [match.group() for match in matches], offsets, tags


def clinical_probes():
    rows = []
    for index, text in enumerate(PROBE_TEXTS, 1):
        words, offsets, tags = tokenize(text, [])
        rows.append(dict(id=f"probe-{index}", text=text, words=words, offsets=offsets,
                         tags=tags, entities=[]))
    return rows


if __name__ == "__main__":
    path = Path("data/corpus.jsonl")
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in build()),
                    encoding="utf-8", newline="\n")
