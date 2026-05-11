"""
로깅 유틸 - loguru 기반.
PDF 데이터.pdf utils/logger.py 명세 그대로 구현.
"""
from __future__ import annotations

import sys
from typing import Any

from loguru import logger as _logger


def setup_logger(level: str = "INFO") -> "type[_logger]":
    """로거 초기화. 기본 핸들러 제거 후 stderr 핸들러 추가."""
    _logger.remove()
    _logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level:<7}</level> | "
            "<cyan>{name}:{function}:{line}</cyan> - {message}"
        ),
        enqueue=True,
        backtrace=False,
        diagnose=False,
    )
    return _logger


def log_ocr_result(stage: str, result: Any) -> None:
    """OCR 단계별 요약 로깅."""
    if isinstance(result, list):
        _logger.info(f"[{stage}] items={len(result)}")
    elif isinstance(result, dict):
        _logger.info(f"[{stage}] keys={list(result.keys())}")
    else:
        _logger.info(f"[{stage}] {type(result).__name__}")


def log_error(stage: str, exc: BaseException) -> None:
    """예외 로깅."""
    _logger.error(f"[{stage}] {type(exc).__name__}: {exc}")


# 모듈 임포트 시 한 번 초기화
logger = setup_logger()
