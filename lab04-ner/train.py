import argparse
import json
import os
import platform
import random
import time
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
import transformers
from transformers import AutoModelForTokenClassification, BertTokenizerFast

from corpus import build, clinical_probes
from ner import TAGS, align, counts, decode, summarize

def batches(rows, tokenizer, settings):
    size = settings["batch_size"]
    for index in range(0, len(rows), size):
        examples = rows[index:index + size]
        inputs = tokenizer([row["words"] for row in examples], is_split_into_words=True,
                           padding=True, truncation=True, max_length=settings["max_length"],
                           return_tensors="pt")
        words = [inputs.word_ids(i) for i in range(len(examples))]
        targets = torch.tensor([align(row["tags"], ids)
                                for row, ids in zip(examples, words, strict=True)])
        yield examples, inputs, words, targets


@torch.inference_mode()
def predict(model, rows, tokenizer, settings):
    model.eval()
    predictions = {}
    correct = total = 0
    for examples, inputs, words, targets in batches(rows, tokenizer, settings):
        ids = model(**inputs).logits.argmax(dim=-1)
        used = targets != -100
        correct += ((ids == targets) & used).sum().item()
        total += used.sum().item()
        for row, predicted, keep, word_ids in zip(examples, ids, used, words, strict=True):
            tags = [TAGS[tag] for tag in predicted[keep].tolist()]
            offsets = [row["offsets"][word] for word, active in zip(word_ids, keep.tolist())
                       if active]
            predictions[row["id"]] = {
                "spans": decode(tags, offsets),
                "truncated": len(offsets) < len(row["words"]),
                "split_words": [row["offsets"][word] for word, count in
                                Counter(word for word in word_ids if word is not None).items()
                                if count > 1],
            }
    return predictions, correct / total


def run(name):
    config = json.loads(Path("configs/models.json").read_text(encoding="utf-8"))
    settings, experiment = config["settings"], config[name]
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(settings["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    rows = build()
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    test = [row for row in rows if row["split"] == "test"]
    source = Path("runs/models") / name
    tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"),
                                  do_lower_case=experiment["do_lower_case"])
    model = AutoModelForTokenClassification.from_pretrained(
        source, local_files_only=True, id2label=dict(enumerate(TAGS)),
        label2id={tag: i for i, tag in enumerate(TAGS)}
    )
    model.bert.requires_grad_(False)
    layers = experiment["train_layers"]
    if layers:
        for layer in model.bert.encoder.layer[-layers:]:
            layer.requires_grad_(True)
    parameters = {key: value for key, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW([
        {"params": model.classifier.parameters()},
        {"params": [p for p in model.bert.parameters() if p.requires_grad],
         "lr": settings["encoder_learning_rate"]},
    ], lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    best_f1 = -1
    log = []
    started = time.monotonic()
    for epoch in range(1, experiment["epochs"] + 1):
        model.train()
        random.shuffle(training)
        losses = []
        for _, inputs, _, targets in batches(training, tokenizer, settings):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=targets).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        predictions, _ = predict(model, validation, tokenizer, settings)
        per_record = [counts(row["entities"], predictions[row["id"]]["spans"])
                      for row in validation]
        f1 = summarize(per_record)["micro"]["f1"]
        record = {"epoch": epoch, "train_loss": sum(losses) / len(losses),
                  "validation_entity_micro_f1": f1}
        log.append(record)
        print(json.dumps(record), flush=True)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_weights = {key: value.detach().clone() for key, value in parameters.items()}
    model.load_state_dict(best_weights, strict=False)
    predictions, accuracy = predict(model, test, tokenizer, settings)
    probe_predictions, _ = predict(model, clinical_probes(), tokenizer, settings)
    result = {"predictions": predictions, "token_accuracy": accuracy, "log": log,
              "probe_predictions": probe_predictions,
              "selected_epoch": best_epoch, "seconds": time.monotonic() - started,
              "environment": {"python": platform.python_version(), "os": platform.platform(),
                              "torch": torch.__version__, "numpy": np.__version__,
                              "transformers": transformers.__version__,
                              "tokenizer": type(tokenizer).__name__}}
    Path(f"runs/{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("scibert", "rubert"))
    run(parser.parse_args().model)
