from __future__ import annotations

import os
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else default


class Settings:
    def __init__(self) -> None:
        backend_dir = Path(__file__).resolve().parent.parent
        cache_dir = backend_dir / ".cache"
        data_dir = backend_dir / "data"

        self.APP_NAME = os.getenv("APP_NAME", "FS-CMA-MM Backend")
        self.APP_VERSION = os.getenv("APP_VERSION", "0.1.0")
        self.APP_ENV = os.getenv("APP_ENV", "dev")
        self.APP_DEBUG = _env_bool("APP_DEBUG", True)
        self.DEBUG = _env_bool("DEBUG", self.APP_DEBUG)
        self.API_PREFIX = os.getenv("API_PREFIX", "/api")

        cors_raw = os.getenv("CORS_ORIGINS", "*")
        self.CORS_ORIGINS = [x.strip() for x in cors_raw.split(",") if x.strip()]

        sqlite_default = backend_dir / "app.db"
        self.DATABASE_URL = os.getenv(
            "DATABASE_URL",
            f"sqlite+aiosqlite:///{sqlite_default.as_posix()}",
        )

        self.SECRET_KEY = os.getenv("SECRET_KEY", "change-this-in-production")
        self.ALGORITHM = os.getenv("ALGORITHM", "HS256")
        self.ACCESS_TOKEN_EXPIRE_MINUTES = _env_int("ACCESS_TOKEN_EXPIRE_MINUTES", 30)
        self.REFRESH_TOKEN_EXPIRE_DAYS = _env_int("REFRESH_TOKEN_EXPIRE_DAYS", 7)
        self.EMAIL_TOKEN_EXPIRE_MINUTES = _env_int("EMAIL_TOKEN_EXPIRE_MINUTES", 30)

        self.MAIL_USERNAME = os.getenv("MAIL_USERNAME", "")
        self.MAIL_PASSWORD = os.getenv("MAIL_PASSWORD", "")
        self.MAIL_FROM = os.getenv("MAIL_FROM", "noreply@example.com")
        self.MAIL_FROM_NAME = os.getenv("MAIL_FROM_NAME", "FS-CMA-MM")
        self.MAIL_PORT = _env_int("MAIL_PORT", 587)
        self.MAIL_SERVER = os.getenv("MAIL_SERVER", "smtp.example.com")
        self.MAIL_STARTTLS = _env_bool("MAIL_STARTTLS", True)
        self.MAIL_SSL_TLS = _env_bool("MAIL_SSL_TLS", False)
        self.USE_CREDENTIALS = _env_bool("USE_CREDENTIALS", True)

        self.ML_DEVICE = os.getenv("ML_DEVICE", "auto")
        self.ML_NUM_CLASSES = _env_int("ML_NUM_CLASSES", 2)
        self.ML_DIM = _env_int("ML_DIM", 768)
        self.ML_THRESHOLD = _env_float("ML_THRESHOLD", 0.5)

        # 多语言文本编码器类型
        # 可选值：
        #   - "bert-base-uncased": 仅英文
        #   - "bert-base-multilingual-cased": 多语言(104种，含中文)
        #   - "xlm-roberta": XLM-RoBERTa (推荐，支持100+语言含中文)
        #   - "chinese-roberta": 中文专用 (hfl/chinese-roberta-wwm-ext)
        self.TEXT_ENCODER_TYPE = os.getenv("TEXT_ENCODER_TYPE", "xlm-roberta")

        # 训练好的模型路径
        default_model_path = r"D:\FS_CMA_MM_Results\final_model.pth"
        self.MODEL_PATH = os.getenv("MODEL_PATH", str(default_model_path))

        self.HF_HOME = os.getenv("HF_HOME", str(cache_dir / "hf"))
        self.TORCH_HOME = os.getenv("TORCH_HOME", str(cache_dir / "torch"))

        self.REQUEST_IMAGE_TIMEOUT_SEC = _env_int("REQUEST_IMAGE_TIMEOUT_SEC", 8)
        self.MAX_IMAGE_DOWNLOAD_BYTES = _env_int("MAX_IMAGE_DOWNLOAD_BYTES", 5 * 1024 * 1024)
        self.ALLOW_PRIVATE_IMAGE_URL = _env_bool("ALLOW_PRIVATE_IMAGE_URL", False)

        domains_raw = os.getenv("ALLOWED_IMAGE_DOMAINS", "")
        self.ALLOWED_IMAGE_DOMAINS = [
            d.strip().lower() for d in domains_raw.split(",") if d.strip()
        ]

        self.DATA_DIR = str(data_dir)


settings = Settings()
