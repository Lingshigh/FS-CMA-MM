"""
FastAPI 路由
"""

from .auth import router as auth_router
from .user import router as user_router
from .detection import router as detection_router

__all__ = ["auth_router", "user_router", "detection_router"]