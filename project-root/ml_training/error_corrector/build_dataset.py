"""
[모델2] 인공 데이터셋 5,000개 생성.
PDF 모델_구성.pdf 모델2 데이터셋 — 자모/받침/자음/정상 케이스 비율 적용.

산출물: train.tsv / val.tsv / test.tsv  (input \\t target)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


# 한글 자모 분해 / 결합
CHO = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")


def decompose(ch: str) -> tuple[str, str, str] | None:
    code = ord(ch)
    if not (0xAC00 <= code <= 0xD7A3):
        return None
    code -= 0xAC00
    cho = CHO[code // (21 * 28)]
    jung = JUNG[(code // 28) % 21]
    jong = JONG[code % 28]
    return cho, jung, jong


def compose(cho: str, jung: str, jong: str) -> str:
    if cho not in CHO or jung not in JUNG or jong not in JONG:
        return cho + jung + jong
    code = 0xAC00 + (CHO.index(cho) * 21 * 28) + (JUNG.index(jung) * 28) + JONG.index(jong)
    return chr(code)


def vowel_swap(word: str, rules: dict) -> str:
    chars = list(word)
    target_indices = [i for i, c in enumerate(chars) if decompose(c)]
    if not target_indices:
        return word
    i = random.choice(target_indices)
    cho, jung, jong = decompose(chars[i])  # type: ignore[misc]
    candidates = rules.get("vowel_swap", {}).get(jung, [])
    if not candidates:
        return word
    new_jung = random.choice(candidates)
    chars[i] = compose(cho, new_jung, jong)
    return "".join(chars)


def consonant_swap(word: str, rules: dict) -> str:
    chars = list(word)
    target_indices = [i for i, c in enumerate(chars) if decompose(c)]
    if not target_indices:
        return word
    i = random.choice(target_indices)
    cho, jung, jong = decompose(chars[i])  # type: ignore[misc]
    candidates = rules.get("consonant_swap", {}).get(cho, [])
    if not candidates:
        return word
    new_cho = random.choice(candidates)
    chars[i] = compose(new_cho, jung, jong)
    return "".join(chars)


def jongseong_modify(word: str) -> str:
    chars = list(word)
    if not chars:
        return word
    i = len(chars) - 1
    parts = decompose(chars[i])
    if not parts:
        return word
    cho, jung, jong = parts
    if jong:
        # 받침 제거
        chars[i] = compose(cho, jung, "")
    else:
        # 받침 추가 (ㄴ/ㄹ/ㄱ 중 하나)
        chars[i] = compose(cho, jung, random.choice(["ㄴ", "ㄹ", "ㄱ"]))
    return "".join(chars)


def make_pair(word: str, rules: dict) -> tuple[str, str, str]:
    """반환: (input, target, category)"""
    ratios = rules.get("ratios", {})
    r = random.random()
    p_v = ratios.get("vowel_swap", 0.6)
    p_j = p_v + ratios.get("jongseong", 0.2)
    p_c = p_j + ratios.get("consonant_swap", 0.1)
    if r < p_v:
        return vowel_swap(word, rules), word, "vowel_swap"
    if r < p_j:
        return jongseong_modify(word), word, "jongseong"
    if r < p_c:
        return consonant_swap(word, rules), word, "consonant_swap"
    return word, word, "normal"


def write_tsv(path: Path, pairs: list[tuple[str, str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("input\ttarget\tcategory\n")
        for inp, tgt, cat in pairs:
            f.write(f"{inp}\t{tgt}\t{cat}\n")


def main(corpus_dir: Path, n_total: int, out_dir: Path, seed: int) -> None:
    random.seed(seed)
    vocab_path = corpus_dir / "vocab.txt"
    rule_path = corpus_dir / "confusion_rules.json"
    if not vocab_path.exists() or not rule_path.exists():
        raise SystemExit(f"먼저 collect_data.py 실행 필요: {corpus_dir}")

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f if line.strip()]
    with open(rule_path, "r", encoding="utf-8") as f:
        rules = json.load(f)

    pairs: list[tuple[str, str, str]] = []
    for _ in range(n_total):
        word = random.choice(vocab)
        pairs.append(make_pair(word, rules))

    random.shuffle(pairs)
    n_train = int(n_total * 0.8)
    n_val = int(n_total * 0.1)
    train, val, test = (
        pairs[:n_train],
        pairs[n_train : n_train + n_val],
        pairs[n_train + n_val :],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / "train.tsv", train)
    write_tsv(out_dir / "val.tsv", val)
    write_tsv(out_dir / "test.tsv", test)
    print(f"train={len(train)}  val={len(val)}  test={len(test)}  → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("./corpus"))
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--out", type=Path, default=Path("./dataset"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.corpus, args.n, args.out, args.seed)
