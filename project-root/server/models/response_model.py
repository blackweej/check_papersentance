"""
응답 데이터 모델
PDF '데이터.pdf' 의 ocr_search() 반환 스펙을 그대로 따름.
"""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class SearchResultItem(BaseModel):
    sentence: str = Field(..., description="복원된 문장")
    line_number: int = Field(..., ge=1, description="원본 문서 내 줄 번호")
    match_type: Literal["exact", "fuzzy", "synonym"] = Field(..., description="매칭 유형")
    highlight_start: int = Field(..., ge=0, description="키워드 시작 인덱스")
    highlight_end: int = Field(..., ge=0, description="키워드 끝 인덱스")
    keyword_positions: list[int] = Field(default_factory=list, description="문장 내 키워드 모든 등장 인덱스")


class OCRSearchResponse(BaseModel):
    status: Literal["success", "error"] = "success"
    keyword: str
    total_count: int
    results: list[SearchResultItem]


class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    error_code: str
    message: str
