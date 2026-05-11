"""
[Stage 3] OCR 파라미터 결정.
PDF 데이터.pdf core/param_selector.py + 데이터_처리_순서.pdf Stage 3 그대로.
"""
from __future__ import annotations

import copy
from typing import Any

import joblib


# =================================================================
# 기본 파라미터 프리셋 (Stage 3 명세)
# =================================================================
BASE_PARAMS_FIRST: dict[str, Any] = {
    "text_threshold": 0.6,
    "low_text": 0.4,
    "link_threshold": 0.4,
    "canvas_size": 2560,
    "mag_ratio": 1.5,
}

BASE_PARAMS_SECOND: dict[str, Any] = {
    "text_threshold": 0.3,
    "low_text": 0.2,
    "link_threshold": 0.2,
    "canvas_size": 2560,
    "mag_ratio": 2.0,
}


# 모델1(Random Forest) 클래스 → 파라미터 프리셋 매핑
# (model_구성.pdf 모델1: 7개 클래스)
PARAM_PRESETS: dict[int, tuple[dict, dict]] = {
    0: (dict(BASE_PARAMS_FIRST), dict(BASE_PARAMS_SECOND)),  # clean
    1: (  # blurry
        {**BASE_PARAMS_FIRST, "text_threshold": 0.5},
        {**BASE_PARAMS_SECOND, "mag_ratio": 2.5},
    ),
    2: (  # low_contrast
        {**BASE_PARAMS_FIRST, "low_text": 0.3},
        {**BASE_PARAMS_SECOND, "low_text": 0.15},
    ),
    3: (  # noisy
        {**BASE_PARAMS_FIRST, "text_threshold": 0.65, "link_threshold": 0.5},
        {**BASE_PARAMS_SECOND, "text_threshold": 0.35},
    ),
    4: (  # skewed
        dict(BASE_PARAMS_FIRST),
        dict(BASE_PARAMS_SECOND),
    ),
    5: (  # low_dpi
        {**BASE_PARAMS_FIRST, "mag_ratio": 2.0, "canvas_size": 3200},
        {**BASE_PARAMS_SECOND, "mag_ratio": 3.0, "canvas_size": 3200},
    ),
    6: (  # combined
        {**BASE_PARAMS_FIRST, "text_threshold": 0.5, "low_text": 0.3},
        {**BASE_PARAMS_SECOND, "mag_ratio": 2.5, "low_text": 0.15},
    ),
}


# =================================================================
# 규칙 기반 파라미터 결정 (MVP)
# =================================================================
def get_rule_based_params(quality_profile: list[str]) -> tuple[dict, dict]:
    """프로파일 기반 파라미터 보정 (Stage 3 명세 그대로)."""
    params_first = copy.deepcopy(BASE_PARAMS_FIRST)
    params_second = copy.deepcopy(BASE_PARAMS_SECOND)

    if "blurry" in quality_profile:
        params_first["text_threshold"] = round(params_first["text_threshold"] - 0.1, 3)
        params_second["mag_ratio"] = 2.5
    if "low_contrast" in quality_profile:
        params_first["low_text"] = round(params_first["low_text"] - 0.1, 3)
        params_second["low_text"] = max(0.1, params_second["low_text"] - 0.05)
    if "noisy" in quality_profile:
        params_first["link_threshold"] = round(params_first["link_threshold"] + 0.1, 3)
    if "skewed" in quality_profile:
        # 회전 보정은 preprocessor에서 처리 → 여기선 추가 보정 없음
        pass
    if "low_dpi" in quality_profile:
        params_first["mag_ratio"] = 2.0
        params_first["canvas_size"] = 3200
        params_second["mag_ratio"] = 3.0
        params_second["canvas_size"] = 3200

    return params_first, params_second


# =================================================================
# 분류기 기반 파라미터 결정 (고도화)
# =================================================================
def load_param_classifier(model_path: str):
    """sklearn 분류기 + (옵션) MinMax scaler 로드.

    반환: (classifier, scaler) 튜플. scaler가 없으면 None.
    """
    classifier = joblib.load(model_path)
    scaler = None
    # 같은 디렉토리에 param_scaler.pkl 이 있으면 같이 로드
    from pathlib import Path
    scaler_path = Path(model_path).parent / "param_scaler.pkl"
    if scaler_path.exists():
        try:
            scaler = joblib.load(scaler_path)
        except Exception:
            scaler = None
    return classifier, scaler


def get_ml_based_params(
    analysis_result: dict,
    classifier,
    scaler=None,
) -> tuple[dict, dict]:
    """6차원 feature → 분류기 → 파라미터 프리셋."""
    feature = [[
        analysis_result["brightness"],
        analysis_result["contrast"],
        analysis_result["blur"],
        analysis_result["skew"],
        float(analysis_result["dpi"]),
        analysis_result["noise"],
    ]]
    if scaler is not None:
        feature = scaler.transform(feature)
    pred_class = int(classifier.predict(feature)[0])
    preset = PARAM_PRESETS.get(pred_class, PARAM_PRESETS[0])
    return copy.deepcopy(preset[0]), copy.deepcopy(preset[1])


# =================================================================
# 통합 진입점
# =================================================================
def select_params(
    quality_profile: list[str],
    analysis_result: dict,
    use_ml: bool = False,
    classifier_path: str | None = None,
) -> tuple[dict, dict]:
    """파라미터 세트 최종 결정 통합."""
    if not use_ml:
        return get_rule_based_params(quality_profile)

    if classifier_path is None:
        # 분류기 경로 미지정 시 규칙 기반으로 fallback
        return get_rule_based_params(quality_profile)

    classifier, scaler = load_param_classifier(classifier_path)
    return get_ml_based_params(analysis_result, classifier, scaler)
