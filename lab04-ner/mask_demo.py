import argparse
import json
from pathlib import Path

from corpus import build
from ner import mask, rules


if __name__ == "__main__":
    records = {row["id"]: row for row in build() if row["split"] == "test"}
    parser = argparse.ArgumentParser(description="Маскирование синтетической тестовой записи")
    parser.add_argument("id", choices=records)
    parser.add_argument("--method", choices=("rules", "scibert", "rubert"), default="rules")
    args = parser.parse_args()
    text = records[args.id]["text"]
    if args.method == "rules":
        spans = rules(text)
    else:
        result = json.loads(Path(f"runs/{args.method}.json").read_text(encoding="utf-8"))
        spans = result["predictions"][args.id]["spans"]
    print(json.dumps({"id": args.id, "before": text, "after": mask(text, spans)}, ensure_ascii=False))
