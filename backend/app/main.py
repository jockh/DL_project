from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time


# routers
from app.api import uploads, inference, foods, feedback, users, auth, admin, review, nutrition, meals
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.database.auth_db import init_auth_db
from app.database.db import init_db
from app.database.audit_db import init_audit_db
from app.database.request_log_db import init_request_log_db
from app.database.health_db import init_health_db
from app.database.session_db import init_session_db
from app.config import get_nutrition_settings
from app.middleware.request_logging import setup_request_logging_middleware

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_auth_db()
    init_session_db()
    init_db()
    init_audit_db()
    init_request_log_db()
    init_health_db()
    yield

app = FastAPI(
    title="Food Recognition Backend",
    description="YOLO + CLIP/CNN + FAISS food recognition backend system",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

setup_request_logging_middleware(app)


# CORS 設定
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request 計時 middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()

    response = await call_next(request)

    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(round(process_time, 4))

    return response


# 全域錯誤處理
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "message": "Internal server error",
            "detail": str(exc),
        },
    )


# 首頁
@app.get("/")
def root():
    return {
        "success": True,
        "message": "Food Recognition Backend API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }





# 健康檢查
@app.get("/health")
def health_check():
    nutrition_settings = get_nutrition_settings()
    effective_enabled_reason = None
    if not nutrition_settings.nutrition_enabled:
        effective_enabled_reason = "disabled_by_config"
    elif not nutrition_settings.has_api_key:
        effective_enabled_reason = "api_key_missing"
    elif not nutrition_settings.has_model:
        effective_enabled_reason = "model_missing"

    openai_nutrition_health = {
        "configured_enabled": nutrition_settings.nutrition_enabled,
        "effective_enabled": nutrition_settings.effectively_enabled,
        "api_key_configured": nutrition_settings.has_api_key,
        "model_configured": nutrition_settings.has_model,
        "model": nutrition_settings.openai_nutrition_model or None,
        "client_initialized": False,
        "effective_disabled_reason": effective_enabled_reason,
    }
    return {
        "success": True,
        "status": "ok",
        "message": "Backend is running",
        "features": {
            "openai_nutrition": openai_nutrition_health,
        },
        "openai_nutrition": {
            "enabled": nutrition_settings.nutrition_enabled,
            "api_key_configured": nutrition_settings.has_api_key,
            "model_configured": nutrition_settings.has_model,
            "client_initialized": False,
        },
    }


# 註冊 API Router
app.include_router(auth.router, prefix="/api/auth", tags=["Auth"])
app.include_router(users.router, prefix="/api/users", tags=["Users"])
app.include_router(uploads.router, prefix="/api/uploads", tags=["Uploads"])
app.include_router(inference.router, prefix="/api/inference", tags=["Inference"])
app.include_router(review.router,prefix="/api/review", tags=["Review"])
app.include_router(nutrition.router, prefix="/api/nutrition", tags=["Nutrition"])
app.include_router(meals.router, prefix="/api/meals", tags=["Meals"])
app.include_router(foods.router, prefix="/api/foods", tags=["Foods"])
app.include_router(feedback.router, prefix="/api/feedback", tags=["Feedback"])
app.include_router(admin.router, prefix="/api/admin", tags=["Admin"])
