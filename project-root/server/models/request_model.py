"""
요청 데이터 모델
실제 OCR 검색은 multipart/form-data 로 들어오므로(UploadFile)
여기서는 form 외 추가 메타데이터/내부 호출용 스키마만 정의한다.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class OCRSearchRequest(BaseModel):
    """문서화 / 내부 호출용 요청 스키마."""

    keyword: str = Field(..., min_length=1, max_length=64, description="검색 키워드")
    max_distance: int = Field(2, ge=0, le=5, description="유사 매칭 허용 편집거리")
    use_ml_params: bool = Field(False, description="OCR 파라미터 ML 분류기 사용 여부")
    use_dl_corrector: bool = Field(False, description="딥러닝 오류 보정 사용 여부")


class HealthCheckResponse(BaseModel):
    status: str = "ok"
    version: str
