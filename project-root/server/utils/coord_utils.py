"""
좌표 계산 유틸
PDF 데이터.pdf utils/coord_utils.py 명세 그대로 구현.
bbox 포맷: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]] (4점, EasyOCR 호환)
"""
from __future__ import annotations

from typing import Sequence


Point = Sequence[int | float]
BBox = Sequence[Point]


def _bbox_to_rect(bbox: BBox) -> tuple[float, float, float, float]:
    """4점 좌표를 (x_min, y_min, x_max, y_max) 사각형으로 변환."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def calc_center(bbox: BBox) -> tuple[float, float]:
    """박스 중심 좌표 (cx, cy)."""
    x_min, y_min, x_max, y_max = _bbox_to_rect(bbox)
    return ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)


def calc_iou(bbox_a: BBox, bbox_b: BBox) -> float:
    """두 박스의 IOU (0.0~1.0)."""
    ax1, ay1, ax2, ay2 = _bbox_to_rect(bbox_a)
    bx1, by1, bx2, by2 = _bbox_to_rect(bbox_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return float(inter_area / union)


def is_same_line(bbox_a: BBox, bbox_b: BBox, threshold: int = 10) -> bool:
    """두 박스의 y중심 차이가 threshold 이내면 같은 줄."""
    _, ay = calc_center(bbox_a)
    _, by = calc_center(bbox_b)
    return abs(ay - by) <= threshold


def sort_by_position(ocr_results: list[dict], axis: str = "xy") -> list[dict]:
    """좌표 기준 정렬.

    axis:
        "x"  : x중심만 기준
        "y"  : y중심만 기준
        "xy" : (y, x) 순 — 줄 → 좌→우 순서
    """
    if axis == "x":
        return sorted(ocr_results, key=lambda r: calc_center(r["bbox"])[0])
    if axis == "y":
        return sorted(ocr_results, key=lambda r: calc_center(r["bbox"])[1])
    if axis == "xy":
        return sorted(
            ocr_results,
            key=lambda r: (calc_center(r["bbox"])[1], calc_center(r["bbox"])[0]),
        )
    raise ValueError(f"unknown axis: {axis}")
