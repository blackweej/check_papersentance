"""
이미지 변환 / 저장 유틸
PDF 데이터.pdf utils/image_utils.py 명세 그대로 구현.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import cv2
import numpy as np


def decode_image(image_bytes: bytes) -> np.ndarray:
    """수신된 이진 이미지 데이터 → OpenCV BGR ndarray.

    반환: shape=(H, W, 3) uint8, BGR
    """
    if not image_bytes:
        raise ValueError("empty image_bytes")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed to decode image (invalid jpg/png)")
    return image


def encode_image(image: np.ndarray, ext: str = ".jpg") -> bytes:
    """OpenCV 이미지 → 인코딩된 이진 데이터 (.jpg / .png)."""
    if ext not in (".jpg", ".jpeg", ".png"):
        raise ValueError(f"unsupported ext: {ext}")
    success, buffer = cv2.imencode(ext, image)
    if not success:
        raise RuntimeError("cv2.imencode failed")
    return buffer.tobytes()


def save_temp_image(image: np.ndarray, temp_dir: str = "/tmp/ocr/") -> str:
    """임시 디렉토리에 jpg로 저장 후 절대 경로 반환."""
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    file_path = str(Path(temp_dir) / f"{uuid.uuid4().hex}.jpg")
    ok = cv2.imwrite(file_path, image)
    if not ok:
        raise RuntimeError(f"failed to save image to {file_path}")
    return file_path


def delete_temp_image(file_path: str) -> bool:
    """임시 이미지 삭제. 성공 여부 반환."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            return True
        return False
    except OSError:
        return False
