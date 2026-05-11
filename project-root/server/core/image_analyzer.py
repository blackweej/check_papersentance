"""
[Stage 1] 이미지 품질 분석.
PDF 데이터.pdf core/image_analyzer.py + 데이터_처리_순서.pdf Stage 1 그대로.

입력 공통:
    image: np.ndarray  shape=(H, W, 3) uint8 BGR

출력:
    run_image_analysis() -> dict (brightness, contrast, blur, skew, dpi, noise, quality_profile)
"""
from __future__ import annotations

import math

import cv2
import numpy as np


# ===== 임계값 (PDF Stage 1 tag_quality_profile 내부 처리 그대로) =====
LOW_CONTRAST_THRESHOLD = 50
BLURRY_THRESHOLD = 100
NOISY_THRESHOLD = 0.15
SKEW_THRESHOLD_DEG = 2
LOW_DPI_THRESHOLD = 200


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def analyze_brightness(image: np.ndarray) -> float:
    """평균 밝기 (0.0~255.0)."""
    gray = _to_gray(image)
    return float(gray.mean())


def analyze_contrast(image: np.ndarray) -> float:
    """표준편차 기반 대비 (0.0~255.0)."""
    gray = _to_gray(image)
    return float(gray.std())


def analyze_blur(image: np.ndarray) -> float:
    """Laplacian variance — 낮을수록 블러."""
    gray = _to_gray(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def analyze_skew(image: np.ndarray) -> float:
    """HoughLinesP 기반 기울기 추정 (-45.0~45.0, 도)."""
    gray = _to_gray(image)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180, threshold=100,
        minLineLength=max(gray.shape) // 4, maxLineGap=20,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        # -45 ~ 45 범위로 정규화
        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90
        angles.append(angle)

    if not angles:
        return 0.0
    return float(np.median(angles))


def estimate_dpi(image: np.ndarray) -> int:
    """문자 영역 평균 높이 기반 DPI 추정.

    근사식: dpi ≈ char_height * 4  (일반 본문 ~12pt 기준)
    문자 영역을 못 찾으면 이미지 높이 기반 보수적 추정.
    """
    gray = _to_gray(image)
    h, w = gray.shape[:2]

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heights = [
        cv2.boundingRect(c)[3]
        for c in contours
        if 5 < cv2.boundingRect(c)[3] < h // 4
    ]
    if heights:
        char_h = float(np.median(heights))
        return int(max(72, min(600, char_h * 4)))

    # fallback: 짧은 변 기준 단순 비례
    return int(max(72, min(600, min(h, w) // 3)))


def analyze_noise(image: np.ndarray) -> float:
    """fastNlMeansDenoising 기반 노이즈 레벨 (0.0~1.0)."""
    gray = _to_gray(image)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    diff = np.abs(gray.astype(np.int16) - denoised.astype(np.int16)).mean()
    return float(min(1.0, diff / 255.0))


def tag_quality_profile(
    brightness: float,
    contrast: float,
    blur: float,
    skew: float,
    dpi: int,
    noise: float,
) -> list[str]:
    """품질 프로파일 태깅.

    가능 태그: low_contrast | blurry | noisy | skewed | low_dpi | clean
    """
    tags: list[str] = []
    if contrast < LOW_CONTRAST_THRESHOLD:
        tags.append("low_contrast")
    if blur < BLURRY_THRESHOLD:
        tags.append("blurry")
    if noise > NOISY_THRESHOLD:
        tags.append("noisy")
    if abs(skew) > SKEW_THRESHOLD_DEG:
        tags.append("skewed")
    if dpi < LOW_DPI_THRESHOLD:
        tags.append("low_dpi")
    if not tags:
        tags.append("clean")
    # brightness는 PDF에서 태그 분기에 직접 쓰이지는 않지만, 보존을 위해 인자만 받음.
    _ = brightness
    return tags


def run_image_analysis(image: np.ndarray) -> dict:
    """전체 분석 통합 실행."""
    brightness = analyze_brightness(image)
    contrast = analyze_contrast(image)
    blur = analyze_blur(image)
    skew = analyze_skew(image)
    dpi = estimate_dpi(image)
    noise = analyze_noise(image)
    profile = tag_quality_profile(brightness, contrast, blur, skew, dpi, noise)
    return {
        "brightness": brightness,
        "contrast": contrast,
        "blur": blur,
        "skew": skew,
        "dpi": dpi,
        "noise": noise,
        "quality_profile": profile,
    }
