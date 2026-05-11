"""
[Stage 2] 적응형 이미지 전처리.
PDF 데이터.pdf core/preprocessor.py + 데이터_처리_순서.pdf Stage 2 그대로.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


# =================================================================
# 개별 전처리 함수
# =================================================================
def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple = (8, 8),
) -> np.ndarray:
    """CLAHE 대비 강화 (LAB 공간 L 채널)."""
    if image.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def apply_sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """3x3 라플라시안 기반 샤프닝."""
    kernel = np.array([
        [0, -1, 0],
        [-1, 5 + (strength - 1.0) * 4, -1],
        [0, -1, 0],
    ], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def apply_unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.0,
    strength: float = 1.5,
) -> np.ndarray:
    """Unsharp Mask: original + strength * (original - blurred)."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_upscale(image: np.ndarray, scale: int = 2) -> np.ndarray:
    """업스케일 (cv2.INTER_CUBIC). scale ∈ {2, 3}."""
    if scale not in (2, 3):
        raise ValueError("scale must be 2 or 3")
    h, w = image.shape[:2]
    return cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """양방향 필터 (엣지 보존 노이즈 제거)."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def apply_morphology(
    image: np.ndarray,
    operation: str = "open",
    kernel_size: tuple = (2, 2),
) -> np.ndarray:
    """모폴로지 연산. operation ∈ {open, close, dilate, erode}."""
    op_map = {
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "dilate": cv2.MORPH_DILATE,
        "erode": cv2.MORPH_ERODE,
    }
    if operation not in op_map:
        raise ValueError(f"invalid operation: {operation}")
    kernel = np.ones(kernel_size, dtype=np.uint8)
    return cv2.morphologyEx(image, op_map[operation], kernel)


def apply_perspective_correct(
    image: np.ndarray,
    corners: list[list[float]],
) -> np.ndarray:
    """4꼭짓점 기반 원근 보정."""
    if len(corners) != 4:
        raise ValueError("corners must contain 4 points")
    src = np.array(corners, dtype=np.float32)
    # 결과 사각형: 입력 4점의 평균 폭/높이 사용
    width = int(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
    height = int(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (width, height))


def apply_deskew(image: np.ndarray, angle: float) -> np.ndarray:
    """기울기 교정 (회전)."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def apply_adaptive_threshold(
    image: np.ndarray,
    block_size: int = 11,
    c: int = 2,
) -> np.ndarray:
    """적응형 이진화 (반환은 그레이스케일)."""
    if block_size % 2 == 0:
        block_size += 1
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size, c,
    )


# =================================================================
# 프로파일 → 파이프라인 매핑 (Stage 2 명세)
# =================================================================
PROFILE_TO_FUNCS: dict[str, list[dict[str, Any]]] = {
    "low_contrast": [
        {"func": "apply_clahe", "params": {"clip_limit": 3.0, "tile_grid_size": (8, 8)}},
        {"func": "apply_sharpen", "params": {"strength": 1.5}},
    ],
    "blurry": [
        {"func": "apply_unsharp_mask", "params": {"sigma": 1.5, "strength": 2.0}},
        {"func": "apply_upscale", "params": {"scale": 3}},
    ],
    "noisy": [
        {"func": "apply_bilateral_filter",
         "params": {"d": 9, "sigma_color": 75, "sigma_space": 75}},
        {"func": "apply_morphology",
         "params": {"operation": "open", "kernel_size": (2, 2)}},
    ],
    "skewed": [
        # angle은 select_preprocessing 단계에서 동적으로 채움 (skew값)
        {"func": "apply_deskew", "params": {"angle": 0.0}},
    ],
    "low_dpi": [
        {"func": "apply_upscale", "params": {"scale": 2}},
    ],
    "clean": [
        {"func": "apply_adaptive_threshold", "params": {"block_size": 11, "c": 2}},
    ],
}


def select_preprocessing(quality_profile: list[str]) -> list[dict]:
    """프로파일 → 적용할 전처리 함수 + 파라미터 목록."""
    pipeline: list[dict] = []
    for tag in quality_profile:
        steps = PROFILE_TO_FUNCS.get(tag)
        if not steps:
            continue
        # 깊은 복사 (params dict 공유 방지)
        for step in steps:
            pipeline.append({
                "func": step["func"],
                "params": dict(step["params"]),
            })
    return pipeline


def run_preprocessing(
    image: np.ndarray,
    quality_profile: list[str],
    skew_angle: float | None = None,
) -> np.ndarray:
    """전체 전처리 통합 실행."""
    pipeline = select_preprocessing(quality_profile)

    # skewed 태그가 있고 skew_angle이 주어지면 deskew 파라미터에 주입
    if skew_angle is not None:
        for step in pipeline:
            if step["func"] == "apply_deskew":
                step["params"]["angle"] = skew_angle

    func_map = {
        "apply_clahe": apply_clahe,
        "apply_sharpen": apply_sharpen,
        "apply_unsharp_mask": apply_unsharp_mask,
        "apply_upscale": apply_upscale,
        "apply_bilateral_filter": apply_bilateral_filter,
        "apply_morphology": apply_morphology,
        "apply_perspective_correct": apply_perspective_correct,
        "apply_deskew": apply_deskew,
        "apply_adaptive_threshold": apply_adaptive_threshold,
    }

    current = image.copy()
    for step in pipeline:
        func = func_map[step["func"]]
        current = func(current, **step["params"])
    return current
