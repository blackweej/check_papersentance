"""
[모델2] 학습된 KoBART 교정 모델 평가.
지표: Exact Match Accuracy / Character-level Accuracy / Levenshtein.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoTokenizer, BartForConditionalGeneration


def levenshtein(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, target: str) -> float:
    if not target:
        return 1.0 if not pred else 0.0
    n = max(len(pred), len(target))
    same = sum(1 for i in range(min(len(pred), len(target))) if pred[i] == target[i])
    return same / n


def main(model_dir: Path, test_tsv: Path, beam: int) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = BartForConditionalGeneration.from_pretrained(model_dir)
    model.eval()

    inputs: list[str] = []
    targets: list[str] = []
    with open(test_tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            inputs.append(row["input"])
            targets.append(row["target"])

    em = 0
    char_acc_total = 0.0
    lev_total = 0
    bs = 16
    with torch.no_grad():
        for i in range(0, len(inputs), bs):
            batch_in = inputs[i : i + bs]
            enc = tokenizer(
                batch_in, return_tensors="pt", padding=True,
                truncation=True, max_length=32,
            )
            gen = model.generate(
                **enc,
                num_beams=beam,
                max_length=32,
                early_stopping=True,
            )
            preds = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for pred, tgt in zip(preds, targets[i : i + bs]):
                if pred.strip() == tgt.strip():
                    em += 1
                char_acc_total += char_accuracy(pred, tgt)
                lev_total += levenshtein(pred, tgt)

    n = max(1, len(inputs))
    print(f"Samples              : {len(inputs)}")
    print(f"Exact Match Accuracy : {em / n:.4f}")
    print(f"Character Accuracy   : {char_acc_total / n:.4f}")
    print(f"Avg Levenshtein      : {lev_total / n:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=Path("./dataset/test.tsv"))
    parser.add_argument("--beam", type=int, default=4)
    args = parser.parse_args()
    main(args.model_dir, args.test, args.beam)
