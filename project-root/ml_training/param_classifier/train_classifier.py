"""
[모델1] OCR 파라미터 분류기 학습 (Random Forest).
PDF 모델_구성.pdf 모델1 학습 흐름 그대로.

산출물: server/data/ml_models/param_classifier.pkl, param_scaler.pkl
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


CLASS_TO_IDX = {
    "clean": 0,
    "blurry": 1,
    "low_contrast": 2,
    "noisy": 3,
    "skewed": 4,
    "low_dpi": 5,
    "combined": 6,
}

FEATURE_KEYS = ["brightness", "contrast", "blur", "skew", "dpi", "noise"]


def load_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "unknown")
            if label not in CLASS_TO_IDX:
                continue
            X.append([float(row[k]) for k in FEATURE_KEYS])
            y.append(CLASS_TO_IDX[label])
    return np.array(X, dtype=np.float64), np.array(y, dtype=np.int64)


def main(csv_path: Path, out_dir: Path) -> None:
    X, y = load_csv(csv_path)
    if len(X) == 0:
        raise SystemExit("no usable samples in csv")

    # MinMax 정규화 (PDF 명세)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 70 / 15 / 15 분할 (val 은 최종 보고용)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_scaled, y, test_size=0.30, stratify=y, random_state=42,
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42,
    )

    # 하이퍼파라미터: PDF 명세
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        criterion="gini",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)

    val_pred = clf.predict(X_val)
    print("=== Validation ===")
    print("accuracy:", accuracy_score(y_val, val_pred))
    print("f1 macro:", f1_score(y_val, val_pred, average="macro"))
    print(classification_report(y_val, val_pred, zero_division=0))

    test_pred = clf.predict(X_te)
    print("=== Test ===")
    print("accuracy:", accuracy_score(y_te, test_pred))
    print("f1 macro:", f1_score(y_te, test_pred, average="macro"))
    print(classification_report(y_te, test_pred, zero_division=0))

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "param_classifier.pkl")
    joblib.dump(scaler, out_dir / "param_scaler.pkl")
    print(f"saved → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True, help="collect_data.py 결과 CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "server" / "data" / "ml_models",
    )
    args = parser.parse_args()
    main(args.csv, args.out)
