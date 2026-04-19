"""
认证路由 - 注册、登录、邮箱验证、Token 刷新
"""
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.schemas.auth import (
    RegisterRequest,
    LoginRequest,
    TokenResponse,
    ResendVerifyRequest,
    RefreshTokenRequest,
    VerifyEmailRequest,
)
from app.services.auth_service import AuthService
from app.core.dependencies import get_current_user
from app.config import settings

router = APIRouter(prefix="/auth", tags=["认证"])


@router.post("/register", status_code=201, summary="用户注册")
async def register(data: RegisterRequest, db: AsyncSession = Depends(get_db)):
    svc = AuthService(db)
    user = await svc.register(data)
    payload = {
        "message": "注册成功，请查收验证码邮件，输入 6 位验证码完成邮箱验证。",
        "user_id": user.id,
        "email": user.email,
    }
    # 开发模式下返回验证码，便于前端联调
    if settings.DEBUG:
        payload["dev_verify_code"] = user.email_verify_token
    return payload


@router.post("/verify-email", summary="邮箱验证")
async def verify_email(
    data: VerifyEmailRequest,
    db: AsyncSession = Depends(get_db),
):
    svc = AuthService(db)
    await svc.verify_email(data.email, data.token)
    return {"message": "邮箱验证成功"}


@router.post("/resend-verification", summary="重发验证码")
async def resend_verification(
    data: ResendVerifyRequest,
    db: AsyncSession = Depends(get_db),
):
    svc = AuthService(db)
    await svc.resend_verification(data.email)
    return {"message": "验证码已重新发送，请查收邮箱。"}


@router.post("/login", response_model=TokenResponse, summary="用户登录")
async def login(data: LoginRequest, db: AsyncSession = Depends(get_db)):
    svc = AuthService(db)
    return await svc.login(data)


@router.post("/refresh", summary="刷新 Token")
async def refresh_token(data: RefreshTokenRequest, db: AsyncSession = Depends(get_db)):
    svc = AuthService(db)
    return await svc.refresh_tokens(data.refresh_token)


@router.get("/session", summary="获取当前登录会话")
async def get_session(current_user: User = Depends(get_current_user)):
    return {
        "user_id": current_user.id,
        "username": current_user.username,
        "email": current_user.email,
        "is_verified": current_user.is_verified,
    }


@router.post("/logout", summary="退出登录")
async def logout():
    # JWT 无状态模式：前端删除本地 token 即可
    return {"message": "已退出登录"}
