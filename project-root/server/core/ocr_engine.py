"""
[Stage 4] OCR 실행 및 병합.
PDF 데이터.pdf core/ocr_engine.py + 데이터_처리_순서.pdf Stage 4 그대로.

EasyOCR 기반. 1회차(정확도) + 저신뢰도 2회차(검출) → IOU 병합.
"""
from __future__ import annotations

from threading import Lock
from typing import Any

import numpy as np

from ..utils.coord_utils import calc_iou as _calc_iou_util


# easyocr.Reader 는 모델 로드가 무거우므로 싱글톤
_READER_CACHE: dict[tuple, Any] = {}
_READER_LOCK = Lock()


def _get_reader(lang: list[str], gpu: bool = False):
    """EasyOCR Reader 싱글톤 획득."""
    import easyocr  # 지연 임포트 (모듈 로드 비용 큼)

    key = (tuple(lang), gpu)
    with _READER_LOCK:
        if key not in _READER_CACHE:
            _READER_CACHE[key] = easyocr.Reader(list(lang), gpu=gpu)
    return _READER_CACHE[key]


def _format_easyocr_results(raw: list) -> list[dict]:
    """[(bbox, text, conf), ...] → [{text, bbox, confidence}, ...]"""
    results = []
    for item in raw:
        bbox, text, conf = item
        # bbox 를 int 좌표 리스트로 정규화
        bbox_int = [[int(round(p[0])), int(round(p[1]))] for p in bbox]
        results.append({
            "text": str(text),
            "bbox": bbox_int,
            "confidence": float(conf),
        })
    return results


# =================================================================
# 1회차 OCR
# =================================================================
def run_ocr_first(
    image: np.ndarray,
    params: dict,
    lang: list[str] | None = None,
    gpu: bool = False,
) -> list[dict]:
    """1회차 OCR (정확도 우선)."""
    lang = lang or ["ko"]
    reader = _get_reader(lang, gpu)
    raw = reader.readtext(image, **params)
    return _format_easyocr_results(raw)


# =================================================================
# 저신뢰도 영역 감지 / 크롭 / 2회차
# =================================================================
def detect_low_confidence(
    ocr_results: list[dict],
    threshold: float = 0.6,
) -> list[dict]:
    """저신뢰도 항목만 필터링."""
    return [r for r in ocr_results if r["confidence"] < threshold]


def _bbox_to_rect(bbox: list[list[int]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def crop_low_confidence_areas(
    image: np.ndarray,
    low_conf_results: list[dict],
    padding: int = 10,
) -> list[dict]:
    """저신뢰도 영역 크롭. 원본 좌표 보존."""
    h, w = image.shape[:2]
    cropped: list[dict] = []
    for r in low_conf_results:
        x_min, y_min, x_max, y_max = _bbox_to_rect(r["bbox"])
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(w, x_max + padding)
        y2 = min(h, y_max + padding)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2].copy()
        cropped.append({
            "cropped_image": crop,
            "original_bbox": r["bbox"],
            "crop_offset": (x1, y1),
        })
    return cropped


def run_ocr_second(
    cropped_areas: list[dict],
    params: dict,
    lang: list[str] | None = None,
    gpu: bool = False,
) -> list[dict]:
    """2회차 OCR. bbox는 원본 좌표 기준으로 복원."""
    if not cropped_areas:
        return []
    lang = lang or ["ko"]
    reader = _get_reader(lang, gpu)

    second_results: list[dict] = []
    for area in cropped_areas:
        crop: np.ndarray = area["cropped_image"]
        ox, oy = area.get("crop_offset", (0, 0))
        raw = reader.readtext(crop, **params)
        for bbox, text, conf in raw:
            restored = [[int(round(p[0])) + ox, int(round(p[1])) + oy] for p in bbox]
            second_results.append({
                "text": str(text),
                "bbox": restored,
                "confidence": float(conf),
            })
    return second_results


# =================================================================
# IOU 계산 / 병합
# =================================================================
def calc_iou(bbox_a: list[list[int]], bbox_b: list[list[int]]) -> float:
    """두 박스 IOU (utils.coord_utils 위임)."""
    return _calc_iou_util(bbox_a, bbox_b)


def merge_ocr_results(
    first_results: list[dict],
    second_results: list[dict],
    iou_threshold: float = 0.5,
) -> list[dict]:
    """1회차 + 2회차 신뢰도 기반 병합."""
    merged = [dict(r) for r in first_results]
    for s in second_results:
        matched = False
        for i, f in enumerate(merged):
            if calc_iou(s["bbox"], f["bbox"]) > iou_threshold:
                if s["confidence"] > f["confidence"]:
                    merged[i] = dict(s)
                matched = True
                break
        if not matched:
            merged.append(dict(s))
    return merged


# =================================================================
# 통합 파이프라인
# =================================================================
def run_ocr_pipeline(
    image: np.ndarray,
    params_first: dict,
    params_second: dict,
    conf_threshold: float = 0.6,
    iou_threshold: float = 0.5,
    crop_padding: int = 10,
    lang: list[str] | None = None,
    gpu: bool = False,
) -> list[dict]:
    """OCR 전체 파이프라인 통합 실행 → merged_results."""
    first = run_ocr_first(image, params_first, lang=lang, gpu=gpu)
    low_conf = detect_low_confidence(first, threshold=conf_threshold)
    cropped = crop_low_confidence_areas(image, low_conf, padding=crop_padding)
    second = run_ocr_second(cropped, params_second, lang=lang, gpu=gpu)
    return merge_ocr_results(first, second, iou_threshold=iou_threshold)
