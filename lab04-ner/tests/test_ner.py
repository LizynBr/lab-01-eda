import unittest
from collections import Counter

from corpus import LABELS, build, tokenize
from ner import TAGS, align, counts, decode, mask, rules


class NerTests(unittest.TestCase):
    def test_corpus(self):
        rows = build()
        self.assertGreaterEqual(len(rows), 120)
        self.assertGreaterEqual(sum(not row["entities"] for row in rows), 30)
        frequencies = Counter(label for row in rows for _, _, label in row["entities"])
        self.assertTrue(all(frequencies[label] >= 25 for label in LABELS))
        groups = {split: {row["group"] for row in rows if row["split"] == split}
                  for split in ("train", "validation", "test")}
        self.assertEqual(len(set.union(*groups.values())), sum(map(len, groups.values())))
        for row in rows:
            self.assertEqual(len(row["words"]), len(row["tags"]))
            self.assertEqual(row["words"], [row["text"][a:b] for a, b in row["offsets"]])
            self.assertEqual(decode(row["tags"], row["offsets"]), list(map(tuple, row["entities"])))

    def test_invalid_span(self):
        for spans in ([(0, 20, "ИМЯ")], [(0, 4, "ИМЯ"), (2, 4, "МЕСТО")]):
            with self.assertRaises(ValueError):
                tokenize("Тест", spans)

    def test_alignment(self):
        ids = [None, 0, 0, 1, None, None]
        self.assertEqual(align(["B-ИМЯ", "O"], ids),
                         [-100, TAGS.index("B-ИМЯ"), -100, 0, -100, -100])

    def test_counts(self):
        self.assertEqual(counts([(0, 4, "ИМЯ"), (5, 6, "ДАТА")],
                                [(0, 4, "ИМЯ"), (5, 7, "ДАТА")]),
                         {("ИМЯ", "TP"): 1, ("ДАТА", "FP"): 1, ("ДАТА", "FN"): 1})

    def test_mask(self):
        text = "До полис DEMO-000001 после."
        spans = rules(text)
        self.assertEqual(mask(text, spans), "До [ИДЕНТИФИКАТОР] после.")
        self.assertEqual(mask(text, spans + [(9, 20, "ИМЯ")]), "До [СУЩНОСТЬ] после.")
