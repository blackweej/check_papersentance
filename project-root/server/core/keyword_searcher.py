"""
[Stage 7] 키워드 검색.
PDF 데이터.pdf core/keyword_searcher.py + 데이터_처리_순서.pdf Stage 7 그대로.
"""
from __future__ import annotations

import json
from pathlib import Path


# =================================================================
# 정확 매칭
# =================================================================
def search_exact_match(
    sentences: list[dict],
    keyword: str,
) -> list[dict]:
    """문장 내 정확 매칭."""
    results: list[dict] = []
    for s in sentences:
        sentence = s["sentence"]
        if keyword in sentence:
            idx = sentence.index(keyword)
            results.append({
                **s,
                "match_type": "exact",
                "highlight_start": idx,
                "highlight_end": idx + len(keyword),
            })
    return results


# =================================================================
# 편집거리 (Levenshtein)
# =================================================================
def calc_levenshtein(word_a: str, word_b: str) -> int:
    """편집거리. python-Levenshtein 우선, 없으면 자체 DP."""
    try:
        import Levenshtein  # type: ignore
        return int(Levenshtein.distance(word_a, word_b))
    except Exception:
        m, n = len(word_a), len(word_b)
        if m == 0:
            return n
        if n == 0:
            return m
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            cur = [i] + [0] * n
            for j in range(1, n + 1):
                cost = 0 if word_a[i - 1] == word_b[j - 1] else 1
                cur[j] = min(
                    cur[j - 1] + 1,       # insertion
                    prev[j] + 1,          # deletion
                    prev[j - 1] + cost,   # substitution
                )
            prev = cur
        return prev[n]


def search_fuzzy_match(
    sentences: list[dict],
    keyword: str,
    max_distance: int = 2,
) -> list[dict]:
    """공백 분할 단어 단위 유사 매칭."""
    results: list[dict] = []
    for s in sentences:
        sentence = s["sentence"]
        for word in sentence.split():
            dist = calc_levenshtein(keyword, word)
            if 0 < dist <= max_distance:
                idx = sentence.find(word)
                if idx < 0:
                    continue
                results.append({
                    **s,
                    "match_type": "fuzzy",
                    "highlight_start": idx,
                    "highlight_end": idx + len(word),
                })
                break  # 한 문장당 한 번만 기록
    return results


# =================================================================
# 동의어 매칭
# =================================================================
def load_synonym_dict(dict_path: str) -> dict[str, list[str]]:
    """동의어 사전 로드."""
    with open(dict_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{dict_path} is not a dict")
    return data


def search_synonym_match(
    sentences: list[dict],
    keyword: str,
    synonym_dict: dict[str, list[str]],
) -> list[dict]:
    """동의어 매칭."""
    synonyms = synonym_dict.get(keyword, [])
    if not synonyms:
        return []
    results: list[dict] = []
    for s in sentences:
        sentence = s["sentence"]
        for syn in synonyms:
            if syn in sentence:
                idx = sentence.index(syn)
                results.append({
                    **s,
                    "match_type": "synonym",
                    "highlight_start": idx,
                    "highlight_end": idx + len(syn),
                })
                break
    return results


# =================================================================
# 키워드 등장 위치 인덱스 / 정렬
# =================================================================
def record_keyword_index(match_results: list[dict]) -> list[dict]:
    """각 문장 내 키워드(또는 매칭 텍스트) 모든 등장 위치 기록."""
    out: list[dict] = []
    for m in match_results:
        sentence = m["sentence"]
        token = sentence[m["highlight_start"] : m["highlight_end"]]
        positions: list[int] = []
        if token:
            start = 0
            while True:
                idx = sentence.find(token, start)
                if idx < 0:
                    break
                positions.append(idx)
                start = idx + max(1, len(token))
        new_m = dict(m)
        new_m["keyword_positions"] = positions or [m["highlight_start"]]
        out.append(new_m)
    return out


def sort_by_korean_order(match_results: list[dict]) -> list[dict]:
    """sentence 기준 가나다순 정렬."""
    return sorted(match_results, key=lambda x: x["sentence"])


# =================================================================
# 통합 실행
# =================================================================
_PRIORITY = {"exact": 0, "synonym": 1, "fuzzy": 2}


def _dedup_by_line(matches: list[dict]) -> list[dict]:
    """동일 line_number는 우선순위(exact > synonym > fuzzy) 높은 1건만."""
    best: dict[int, dict] = {}
    for m in matches:
        ln = m["line_number"]
        if ln not in best or _PRIORITY[m["match_type"]] < _PRIORITY[best[ln]["match_type"]]:
            best[ln] = m
    return list(best.values())


def run_keyword_search(
    sentences: list[dict],
    keyword: str,
    max_distance: int = 2,
    synonym_dict_path: str | None = None,
) -> list[dict]:
    """키워드 검색 통합 실행."""
    exact = search_exact_match(sentences, keyword)
    fuzzy = search_fuzzy_match(sentences, keyword, max_distance=max_distance)

    synonym_dict: dict[str, list[str]] = {}
    if synonym_dict_path and Path(synonym_dict_path).exists():
        synonym_dict = load_synonym_dict(synonym_dict_path)
    synonym = search_synonym_match(sentences, keyword, synonym_dict)

    all_matches = exact + synonym + fuzzy
    deduped = _dedup_by_line(all_matches)
    indexed = record_keyword_index(deduped)
    return sort_by_korean_order(indexed)
