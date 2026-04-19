"""
FastAPI 应用入口
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import create_tables
from app.routers import auth, user, detection, training


@asynccontextmanager
async def lifespan(app: FastAPI):
    await create_tables()
    print(f"[STARTUP] {settings.APP_NAME} v{settings.APP_VERSION} started")
    yield
    print("[SHUTDOWN] application stopping")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    docs_url=f"{settings.API_PREFIX}/docs",
    redoc_url=f"{settings.API_PREFIX}/redoc",
    openapi_url=f"{settings.API_PREFIX}/openapi.json",
    lifespan=lifespan,
)

_allow_credentials = False if "*" in settings.CORS_ORIGINS else True

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router,      prefix=settings.API_PREFIX)
app.include_router(user.router,      prefix=settings.API_PREFIX)
app.include_router(detection.router, prefix=settings.API_PREFIX)
app.include_router(training.router,  prefix=settings.API_PREFIX)


@app.get("/")
async def root():
    return {"name": settings.APP_NAME, "version": settings.APP_VERSION,
            "docs": f"{settings.API_PREFIX}/docs", "status": "running"}


@app.get("/health")
async def health():
    return {"status": "ok"}
