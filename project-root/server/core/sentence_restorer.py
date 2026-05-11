"""
[Stage 6] 문장 복원.
PDF 데이터.pdf core/sentence_restorer.py + 데이터_처리_순서.pdf Stage 6 그대로.
"""
from __future__ import annotations

import re

from ..utils.coord_utils import calc_center


# =================================================================
# 같은 줄로 묶기
# =================================================================
def group_words_by_line(
    ocr_results: list[dict],
    line_threshold: int = 10,
) -> list[list[dict]]:
    """y중심 좌표 기준으로 같은 줄 단어들을 묶음."""
    if not ocr_results:
        return []

    # (cx, cy) 부착
    decorated = []
    for r in ocr_results:
        cx, cy = calc_center(r["bbox"])
        decorated.append((cy, cx, r))
    decorated.sort(key=lambda x: x[0])  # y 오름차순

    line_groups: list[list[dict]] = []
    current_line: list[tuple[float, float, dict]] = [decorated[0]]
    current_y = decorated[0][0]

    for cy, cx, r in decorated[1:]:
        if abs(cy - current_y) <= line_threshold:
            current_line.append((cy, cx, r))
            # 동일 줄 내에서는 y 평균을 점진적으로 업데이트
            current_y = sum(d[0] for d in current_line) / len(current_line)
        else:
            current_line.sort(key=lambda d: d[1])
            line_groups.append([d[2] for d in current_line])
            current_line = [(cy, cx, r)]
            current_y = cy

    current_line.sort(key=lambda d: d[1])
    line_groups.append([d[2] for d in current_line])
    return line_groups


# =================================================================
# 잘못된 줄바꿈 연결
# =================================================================
_END_PUNCT = re.compile(r"[\.\?\!。\?\!]\s*$")


def connect_broken_lines(
    line_groups: list[list[dict]],
    gap_threshold: int = 30,
) -> list[list[dict]]:
    """줄 끝이 마침표류로 끝나지 않고 다음 줄과 y간격이 가까우면 병합."""
    if len(line_groups) <= 1:
        return [list(g) for g in line_groups]

    merged: list[list[dict]] = [list(line_groups[0])]
    for next_line in line_groups[1:]:
        prev_line = merged[-1]
        prev_text = " ".join(w["text"] for w in prev_line)
        prev_y = max(calc_center(w["bbox"])[1] for w in prev_line)
        next_y = min(calc_center(w["bbox"])[1] for w in next_line)
        if (
            not _END_PUNCT.search(prev_text)
            and (next_y - prev_y) <= gap_threshold
        ):
            merged[-1].extend(next_line)
        else:
            merged.append(list(next_line))
    return merged


# =================================================================
# 노이즈 제거
# =================================================================
def remove_noise_chars(
    text: str,
    keep_pattern: str = r"[가-힣a-zA-Z0-9\s\.\,\-]",
) -> str:
    """keep_pattern 에 매칭되지 않는 문자를 제거."""
    return "".join(re.findall(keep_pattern, text))


# =================================================================
# 문장 빌드
# =================================================================
def build_sentences(line_groups: list[list[dict]]) -> list[dict]:
    """라인 그룹 → [{sentence, line_number, word_details}, ...]"""
    sentences: list[dict] = []
    for line_idx, line in enumerate(line_groups):
        words = [remove_noise_chars(w["text"]) for w in line]
        words = [w for w in words if w]
        sentence = " ".join(words)
        sentences.append({
            "sentence": sentence,
            "line_number": line_idx + 1,
            "word_details": line,
        })
    return sentences


# =================================================================
# 통합 실행
# =================================================================
def run_sentence_restore(
    ocr_results: list[dict],
    line_threshold: int = 10,
    gap_threshold: int = 30,
) -> list[dict]:
    """문장 복원 전체 실행."""
    grouped = group_words_by_line(ocr_results, line_threshold=line_threshold)
    connected = connect_broken_lines(grouped, gap_threshold=gap_threshold)
    return build_sentences(connected)
