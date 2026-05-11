"""
[모델2] KoBART 부분 파인튜닝 학습 스크립트.
PDF 모델_구성.pdf 모델2 학습 흐름 그대로 (전략 B).

- Encoder 전체 동결
- Decoder layer 1~4 동결 / 5~6 + LM head 학습
- CrossEntropy + label_smoothing 0.1
- AdamW, lr 5e-5, batch 16, epochs 8, beam_size 4
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    BartForConditionalGeneration,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


BASE_MODEL = "gogamza/kobart-base-v2"
MAX_LEN = 32


class TsvPairDataset(Dataset):
    def __init__(self, tsv_path: Path, tokenizer):
        self.tokenizer = tokenizer
        self.pairs: list[tuple[str, str]] = []
        with open(tsv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                self.pairs.append((row["input"], row["target"]))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        inp, tgt = self.pairs[idx]
        enc = self.tokenizer(
            inp, max_length=MAX_LEN, truncation=True, padding=False,
        )
        with self.tokenizer.as_target_tokenizer():
            dec = self.tokenizer(
                tgt, max_length=MAX_LEN, truncation=True, padding=False,
            )
        enc["labels"] = dec["input_ids"]
        return enc


def freeze_partial(model: BartForConditionalGeneration) -> None:
    """PDF 모델2 freeze 설정: encoder 전체 + decoder layer 1~4 동결."""
    # Encoder 전체 동결
    for p in model.model.encoder.parameters():
        p.requires_grad = False
    # Decoder 처음 4개 layer 동결 (총 6개 중 인덱스 0~3)
    for i, layer in enumerate(model.model.decoder.layers):
        if i < 4:
            for p in layer.parameters():
                p.requires_grad = False
    # 임베딩도 동결 (encoder/decoder 공유)
    for p in model.model.shared.parameters():
        p.requires_grad = False

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {n_train:,} / total: {n_total:,}")


def main(
    dataset_dir: Path,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BartForConditionalGeneration.from_pretrained(BASE_MODEL)
    freeze_partial(model)

    train_ds = TsvPairDataset(dataset_dir / "train.tsv", tokenizer)
    val_ds = TsvPairDataset(dataset_dir / "val.tsv", tokenizer)

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_steps=500,
        max_grad_norm=1.0,
        lr_scheduler_type="linear",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        label_smoothing_factor=0.1,
        predict_with_generate=True,
        generation_max_length=MAX_LEN,
        generation_num_beams=4,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"saved → {final_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("./dataset"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "server"
        / "data"
        / "ml_models"
        / "error_corrector",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()
    main(args.dataset, args.out, args.epochs, args.batch_size, args.lr)
