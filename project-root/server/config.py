"""
환경변수 / 설정값 관리 모듈
PDF '데이터 처리 순서'의 각 Stage에서 사용되는 임계값/경로를 한 곳에서 관리한다.
"""
from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    # ===== 서버 =====
    APP_NAME: str = "OCR Keyword Search API"
    APP_VERSION: str = "0.1.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    # ===== OCR =====
    OCR_LANGS: list[str] = ["ko"]
    OCR_USE_GPU: bool = False
    CONF_THRESHOLD: float = 0.6           # 저신뢰도 컷오프 (Stage 4)
    IOU_THRESHOLD: float = 0.5            # 1/2회차 병합 IOU (Stage 4)
    CROP_PADDING: int = 10                # 저신뢰도 영역 크롭 여백

    # ===== 문장 복원 (Stage 6) =====
    LINE_THRESHOLD: int = 10              # 같은 줄 판단 y오차 (px)
    GAP_THRESHOLD: int = 30               # 줄 연결 판단 y간격 (px)

    # ===== 키워드 검색 (Stage 7) =====
    FUZZY_MAX_DISTANCE: int = 2

    # ===== ML 사용 여부 =====
    USE_ML_PARAMS: bool = False           # Stage 3 모델1 사용 여부
    USE_DL_CORRECTOR: bool = False        # Stage 5 모델2 사용 여부

    # ===== 경로 =====
    DATA_DIR: Path = BASE_DIR / "data"
    RULE_DICT_DIR: Path = DATA_DIR / "rule_dicts"
    ML_MODEL_DIR: Path = DATA_DIR / "ml_models"
    OCR_ERROR_PATTERNS_PATH: Path = RULE_DICT_DIR / "ocr_error_patterns.json"
    SYNONYM_DICT_PATH: Path = RULE_DICT_DIR / "synonym_dict.json"
    PARAM_CLASSIFIER_PATH: Path = ML_MODEL_DIR / "param_classifier.pkl"
    PARAM_SCALER_PATH: Path = ML_MODEL_DIR / "param_scaler.pkl"
    ERROR_CORRECTOR_DIR: Path = ML_MODEL_DIR / "error_corrector"

    # ===== 임시 이미지 =====
    TEMP_IMAGE_DIR: Path = Path("/tmp/ocr/")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
