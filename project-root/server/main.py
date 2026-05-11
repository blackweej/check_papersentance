"""
FastAPI 앱 진입점.
실행: `uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload`
(server/ 의 부모 디렉토리에서 실행)
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import ocr_router
from .config import settings
from .utils.logger import logger


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="부동산 서류 OCR + 키워드 검색 API",
)

# Flutter 앱 → 로컬 dev 서버용 CORS 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(ocr_router.router)


@app.get("/")
async def root() -> dict:
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "endpoints": ["/ocr/health", "/ocr/search"],
    }


@app.on_event("startup")
async def on_startup() -> None:
    logger.info(f"{settings.APP_NAME} v{settings.APP_VERSION} starting...")
    logger.info(f"USE_ML_PARAMS={settings.USE_ML_PARAMS}, USE_DL_CORRECTOR={settings.USE_DL_CORRECTOR}")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    logger.info("shutdown")
