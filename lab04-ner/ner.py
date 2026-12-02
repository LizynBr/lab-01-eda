import re
from collections import Counter

from corpus import LABELS

RULES = {
    "ПОЧТА": re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]+"),
    "ТЕЛЕФОН": re.compile(r"(?<!\d)(?:\+1[ -])?(?:\(202\)|202)[ -]555[ -]01\d{2}(?!\d)"),
    "ИДЕНТИФИКАТОР": re.compile(r"\bполис\s+DEMO-\d{6}\b", re.IGNORECASE),
}
TAGS = ["O"] + [f"{bio}-{label}" for label in LABELS for bio in ("B", "I")]


def rules(text):
    return sorted((match.start(), match.end(), label)
                  for label, pattern in RULES.items() for match in pattern.finditer(text))


def align(tags, word_ids):
    previous = None
    result = []
    for word in word_ids:
        result.append(-100 if word is None or word == previous else TAGS.index(tags[word]))
        previous = word
    return result


def decode(tags, offsets):
    spans = []
    active = None
    for tag, (start, end) in zip(tags, offsets, strict=True):
        if tag.startswith("I-") and active and tag[2:] == active[2]:
            active = (active[0], end, active[2])
            continue
        if active:
            spans.append(active)
        active = (start, end, tag[2:]) if tag != "O" else None
    if active:
        spans.append(active)
    return spans


def counts(gold, predicted):
    gold, predicted = set(map(tuple, gold)), set(map(tuple, predicted))
    return Counter(
        (label, metric)
        for metric, spans in (("TP", gold & predicted), ("FP", predicted - gold),
                              ("FN", gold - predicted))
        for _, _, label in spans
    )


def scores(tp, fp, fn):
    return {
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
    }


def summarize(per_record, labels=LABELS):
    totals = sum(per_record, Counter())
    classes = {
        label: scores(*(totals[label, metric] for metric in ("TP", "FP", "FN")))
        | {"missed": totals[label, "FN"]}
        for label in labels
    }
    return {
        "classes": classes,
        "micro": scores(*(sum(totals[label, metric] for label in labels)
                          for metric in ("TP", "FP", "FN"))),
        "macro": {key: sum(row[key] for row in classes.values()) / len(labels)
                  for key in ("precision", "recall", "f1")},
    }


def mask(text, spans):
    merged = []
    for start, end, label in sorted(spans):
        if not (0 <= start < end <= len(text) and label in LABELS):
            raise ValueError("Недопустимый диапазон маскирования")
        if merged and start < merged[-1][1]:
            left, right, previous_label = merged.pop()
            label = label if label == previous_label else "СУЩНОСТЬ"
            merged.append((left, max(right, end), label))
        else:
            merged.append((start, end, label))
    for start, end, label in reversed(merged):
        text = f"{text[:start]}[{label}]{text[end:]}"
    return text
