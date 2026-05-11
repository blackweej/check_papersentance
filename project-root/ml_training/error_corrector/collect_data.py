"""
[모델2] 부동산 용어 사전 + 자모 오인식 규칙 수집.
PDF 모델_구성.pdf 모델2 학습 흐름의 [부동산 용어 사전 작성] + [자모 오인식 규칙 정의].

산출물:
    vocab.txt              # 정답 용어 목록 (1줄 1단어)
    confusion_rules.json   # 자모/받침/자음 오인식 규칙 정의
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


# 1주차 산출물에 포함될 부동산 용어 시드 (300~500개로 확장 권장)
SEED_VOCAB: list[str] = [
    "근저당권", "근저당권설정", "소유권", "소유권이전", "소유권이전등기",
    "전세권", "전세권설정", "임차권", "지상권", "지역권",
    "유치권", "질권", "저당권", "가등기", "본등기",
    "신탁등기", "공동담보", "공동담보목록", "임야대장", "토지대장",
    "건축물대장", "등기부등본", "등기사항전부증명서", "갑구", "을구",
    "표제부", "지번", "지목", "면적", "대지권",
    "공유자", "단독소유", "공유지분", "근저당설정계약", "근저당말소",
    "전세금", "임대차", "임대인", "임차인", "보증금",
    "월세", "전세", "관리비", "재건축", "재개발",
    "도시계획", "용도지역", "용도지구", "건폐율", "용적률",
]

# 자모/받침/자음 오인식 규칙 (PDF 모델2 인공 데이터 생성 규칙)
CONFUSION_RULES = {
    "vowel_swap": {  # 자모 오인식 (60%)
        "ㅓ": ["ㅗ", "ㅏ"],
        "ㅗ": ["ㅓ", "ㅏ"],
        "ㅏ": ["ㅓ", "ㅗ"],
        "ㅜ": ["ㅗ"],
        "ㅡ": ["ㅣ"],
        "ㅣ": ["ㅡ"],
    },
    "consonant_swap": {  # 자음 오인식 (10%)
        "ㄴ": ["ㄹ"],
        "ㄹ": ["ㄴ"],
        "ㅂ": ["ㅁ"],
        "ㅁ": ["ㅂ"],
        "ㅈ": ["ㅊ", "ㅉ"],
        "ㅊ": ["ㅈ"],
        "ㅅ": ["ㅆ", "ㅉ"],
    },
    "jongseong_drop_or_add": {  # 받침 누락/추가 (20%)
        "drop_prob": 0.5,        # 마지막 글자 받침 제거
        "add_examples": {
            "전세": "전셀",
            "임차": "임찰",
        },
    },
    "ratios": {                  # 인공 데이터 비율
        "vowel_swap": 0.60,
        "jongseong": 0.20,
        "consonant_swap": 0.10,
        "normal": 0.10,
    },
}


def main(out_dir: Path, vocab_extra: Path | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = list(dict.fromkeys(SEED_VOCAB))
    if vocab_extra and vocab_extra.exists():
        with open(vocab_extra, "r", encoding="utf-8") as f:
            extra = [line.strip() for line in f if line.strip()]
        vocab = list(dict.fromkeys(vocab + extra))

    vocab_path = out_dir / "vocab.txt"
    with open(vocab_path, "w", encoding="utf-8") as f:
        f.write("\n".join(vocab))

    rule_path = out_dir / "confusion_rules.json"
    with open(rule_path, "w", encoding="utf-8") as f:
        json.dump(CONFUSION_RULES, f, ensure_ascii=False, indent=2)

    print(f"vocab : {len(vocab)} terms → {vocab_path}")
    print(f"rules : → {rule_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("./corpus"))
    parser.add_argument(
        "--vocab-extra",
        type=Path,
        default=None,
        help="추가 부동산 용어가 든 텍스트 파일(1줄 1단어).",
    )
    args = parser.parse_args()
    main(args.out, args.vocab_extra)
