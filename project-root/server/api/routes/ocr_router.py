"""
OCR 관련 엔드포인트.
PDF 데이터.pdf api/routes/ocr_router.py + 데이터_처리_순서.pdf 전체 흐름 통합.

- POST /ocr/search   : 이미지 + 키워드 → 매칭 결과
- GET  /ocr/health   : 서버 상태 확인
"""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from ...config import settings
from ...core import (
    image_analyzer,
    preprocessor,
    param_selector,
    ocr_engine,
    error_corrector,
    sentence_restorer,
    keyword_searcher,
)
from ...models.response_model import OCRSearchResponse, SearchResultItem
from ...utils.image_utils import decode_image
from ...utils.logger import logger, log_error


router = APIRouter(prefix="/ocr", tags=["ocr"])


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": settings.APP_VERSION}


@router.post("/search", response_model=OCRSearchResponse)
async def ocr_search(
    image: UploadFile = File(..., description="이진 이미지 파일 (jpg/png)"),
    keyword: str = Form(..., min_length=1, max_length=64),
) -> JSONResponse:
    """이미지 + 키워드 → OCR 후 매칭 결과 반환."""
    # ----- Stage 0: 디코드 -----
    try:
        image_bytes = await image.read()
        original_image = decode_image(image_bytes)
    except Exception as e:
        log_error("decode", e)
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")

    try:
        # ----- Stage 1: 품질 분석 -----
        analysis_result = image_analyzer.run_image_analysis(original_image)
        quality_profile: list[str] = analysis_result["quality_profile"]
        logger.info(f"[stage1] profile={quality_profile}")

        # ----- Stage 2: 적응형 전처리 -----
        preprocessed = preprocessor.run_preprocessing(
            original_image,
            quality_profile,
            skew_angle=analysis_result["skew"],
        )

        # ----- Stage 3: 파라미터 결정 -----
        params_first, params_second = param_selector.select_params(
            quality_profile,
            analysis_result,
            use_ml=settings.USE_ML_PARAMS,
            classifier_path=str(settings.PARAM_CLASSIFIER_PATH)
                if settings.USE_ML_PARAMS else None,
        )

        # ----- Stage 4: OCR 파이프라인 -----
        merged_results = ocr_engine.run_ocr_pipeline(
            preprocessed,
            params_first,
            params_second,
            conf_threshold=settings.CONF_THRESHOLD,
            iou_threshold=settings.IOU_THRESHOLD,
            crop_padding=settings.CROP_PADDING,
            lang=settings.OCR_LANGS,
            gpu=settings.OCR_USE_GPU,
        )
        logger.info(f"[stage4] ocr_count={len(merged_results)}")

        # ----- Stage 5: 오류 보정 -----
        corrected_results = error_corrector.run_error_correction(
            merged_results,
            conf_threshold=settings.CONF_THRESHOLD,
            use_dl=settings.USE_DL_CORRECTOR,
            rule_dict_path=str(settings.OCR_ERROR_PATTERNS_PATH),
            dl_model_path=str(settings.ERROR_CORRECTOR_DIR)
                if settings.USE_DL_CORRECTOR else None,
        )

        # ----- Stage 6: 문장 복원 -----
        sentences = sentence_restorer.run_sentence_restore(
            corrected_results,
            line_threshold=settings.LINE_THRESHOLD,
            gap_threshold=settings.GAP_THRESHOLD,
        )

        # ----- Stage 7: 키워드 검색 -----
        final_results = keyword_searcher.run_keyword_search(
            sentences,
            keyword,
            max_distance=settings.FUZZY_MAX_DISTANCE,
            synonym_dict_path=str(settings.SYNONYM_DICT_PATH),
        )

    except HTTPException:
        raise
    except Exception as e:
        log_error("pipeline", e)
        raise HTTPException(status_code=500, detail=str(e))

    # ----- Stage 8: 응답 생성 -----
    response = OCRSearchResponse(
        status="success",
        keyword=keyword,
        total_count=len(final_results),
        results=[
            SearchResultItem(
                sentence=r["sentence"],
                line_number=r["line_number"],
                match_type=r["match_type"],
                highlight_start=r["highlight_start"],
                highlight_end=r["highlight_end"],
                keyword_positions=r.get("keyword_positions", [r["highlight_start"]]),
            )
            for r in final_results
        ],
    )
    return JSONResponse(content=response.model_dump())
