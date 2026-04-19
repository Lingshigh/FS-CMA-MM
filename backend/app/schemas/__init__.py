"""
Pydantic V2 模式定义
"""

from .auth import (
    RegisterRequest,
    LoginRequest,
    VerifyEmailRequest,
    ResendVerifyRequest,
    TokenResponse,
    RefreshTokenRequest,
    PasswordResetRequest,
    PasswordResetConfirm,
)
from .user import (
    UserProfile,
    UpdateProfileRequest,
    ChangePasswordRequest,
    UserStatsResponse,
)
from .detection import (
    DetectionRequest,
    DetectionResponse,
    DetectionResult,
    AttentionWeights,
    DetectionHistoryItem,
)

__all__ = [
    # 认证
    "RegisterRequest",
    "LoginRequest",
    "VerifyEmailRequest",
    "ResendVerifyRequest",
    "TokenResponse",
    "RefreshTokenRequest",
    "PasswordResetRequest",
    "PasswordResetConfirm",
    # 用户
    "UserProfile",
    "UpdateProfileRequest",
    "ChangePasswordRequest",
    "UserStatsResponse",
    # 检测
    "DetectionRequest",
    "DetectionResponse",
    "DetectionResult",
    "AttentionWeights",
    "DetectionHistoryItem",
]
