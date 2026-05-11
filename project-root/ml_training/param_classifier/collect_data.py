"""
[모델1] 이미지 품질 지표 데이터 수집 스크립트.
PDF 모델_구성.pdf 모델1 학습 흐름의 [Feature 추출] 단계.

사용법:
    python collect_data.py --raw-dir ./raw --out features.csv

- raw-dir 하위에는 원본 + 변형 이미지가 들어 있다고 가정.
- 각 이미지에 대해 image_analyzer 의 6개 지표를 추출하고
  파일명에서 (또는 부모 폴더에서) 라벨을 추정해 CSV로 저장.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import sys

# 서버 모듈 임포트를 위한 경로 추가
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.core.image_analyzer import run_image_analysis  # noqa: E402


CLASS_NAMES = [
    "clean", "blurry", "low_contrast", "noisy", "skewed", "low_dpi", "combined",
]


def infer_label(path: Path) -> str:
    """파일명/부모폴더에서 라벨 유추. 없으면 'unknown'."""
    name = path.stem.lower()
    parent = path.parent.name.lower()
    for cls in CLASS_NAMES:
        if cls in name or cls in parent:
            return cls
    return "unknown"


def main(raw_dir: Path, out_csv: Path) -> None:
    rows: list[dict] = []
    for img_path in sorted(raw_dir.rglob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[skip] cannot read {img_path}")
            continue
        feats = run_image_analysis(img)
        rows.append({
            "filepath": str(img_path),
            "brightness": feats["brightness"],
            "contrast": feats["contrast"],
            "blur": feats["blur"],
            "skew": feats["skew"],
            "dpi": feats["dpi"],
            "noise": feats["noise"],
            "label": infer_label(img_path),
        })

    if not rows:
        print("no images found")
        return

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} samples → {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("features.csv"))
    args = parser.parse_args()
    main(args.raw_dir, args.out)
