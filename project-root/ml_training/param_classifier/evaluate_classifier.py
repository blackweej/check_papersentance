"""
[모델1] 분류기 성능 평가.
주 지표: Accuracy / F1(macro) / Confusion Matrix / Feature Importance.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from train_classifier import CLASS_TO_IDX, FEATURE_KEYS, load_csv


def main(csv_path: Path, model_dir: Path) -> None:
    X, y = load_csv(csv_path)
    if len(X) == 0:
        raise SystemExit("no samples")

    clf = joblib.load(model_dir / "param_classifier.pkl")
    scaler = joblib.load(model_dir / "param_scaler.pkl")
    X_scaled = scaler.transform(X)

    pred = clf.predict(X_scaled)

    print("Accuracy :", accuracy_score(y, pred))
    print("F1 macro :", f1_score(y, pred, average="macro"))
    print("\n[Classification Report]")
    print(classification_report(y, pred, zero_division=0))

    print("[Confusion Matrix]")
    cm = confusion_matrix(y, pred, labels=list(CLASS_TO_IDX.values()))
    header = "          " + " ".join(f"{k[:6]:>7}" for k in CLASS_TO_IDX.keys())
    print(header)
    for cls, row in zip(CLASS_TO_IDX.keys(), cm):
        print(f"{cls[:8]:<10}" + " ".join(f"{v:>7d}" for v in row))

    print("\n[Feature Importance]")
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1]
    for idx in order:
        print(f"  {FEATURE_KEYS[idx]:<12} {importances[idx]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "server" / "data" / "ml_models",
    )
    args = parser.parse_args()
    main(args.csv, args.model_dir)
