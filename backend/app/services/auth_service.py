"""
认证业务逻辑服务
"""
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.user import User
from app.schemas.auth import RegisterRequest, LoginRequest
from app.core.security import (
    hash_password,
    verify_password,
    create_access_token,
    create_refresh_token,
    generate_verify_code,
    decode_token,
)
from app.services.email_service import send_verification_email
from app.config import settings


class AuthService:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def register(self, data: RegisterRequest) -> User:
        # 检查邮箱/用户名是否已占用
        if await self._exists(User.email, data.email):
            raise HTTPException(status.HTTP_409_CONFLICT, "邮箱已被注册")
        if await self._exists(User.username, data.username):
            raise HTTPException(status.HTTP_409_CONFLICT, "用户名已被使用")

        code = generate_verify_code()
        expires = datetime.now(timezone.utc) + timedelta(
            minutes=settings.EMAIL_TOKEN_EXPIRE_MINUTES
        )

        user = User(
            username=data.username,
            email=data.email,
            hashed_password=hash_password(data.password),
            display_name=data.username,
            is_active=True,
            is_verified=False,
            email_verify_token=code,
            email_verify_expires=expires,
        )
        self.db.add(user)
        await self.db.flush()

        try:
            await send_verification_email(data.email, data.username, code)
        except Exception as exc:
            print(f"[WARN] 验证邮件发送失败: {exc}")

        return user

    async def verify_email(self, email: str, code: str) -> bool:
        user = await self._get_user_by_email(email)
        if user.is_verified:
            return True
        if user.email_verify_token != code:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "验证码错误")

        now = datetime.now(timezone.utc)
        expires = user.email_verify_expires
        if expires:
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if now > expires:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "验证码已过期，请重新发送")

        user.is_verified = True
        user.email_verify_token = None
        user.email_verify_expires = None
        return True

    async def resend_verification(self, email: str) -> None:
        user = await self._get_user_by_email(email)
        if user.is_verified:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "邮箱已完成验证")

        code = generate_verify_code()
        user.email_verify_token = code
        user.email_verify_expires = datetime.now(timezone.utc) + timedelta(
            minutes=settings.EMAIL_TOKEN_EXPIRE_MINUTES
        )
        await send_verification_email(email, user.username, code)

    async def login(self, data: LoginRequest) -> dict:
        result = await self.db.execute(select(User).where(User.email == data.email))
        user = result.scalar_one_or_none()

        if not user or not verify_password(data.password, user.hashed_password):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "邮箱或密码错误",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not user.is_active:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "账号已被停用")

        user.last_login = datetime.now(timezone.utc)

        return {
            "access_token": create_access_token(user.id),
            "refresh_token": create_refresh_token(user.id),
            "token_type": "bearer",
            "user_id": user.id,
            "username": user.username,
            "is_verified": user.is_verified,
        }

    async def refresh_tokens(self, refresh_token: str) -> dict:
        payload = decode_token(refresh_token)
        if not payload or payload.get("type") != "refresh":
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Refresh token 无效")
        try:
            user_id = int(payload["sub"])
        except (ValueError, TypeError, KeyError):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Refresh token 无效")

        result = await self.db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        if not user or not user.is_active:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "用户不存在或已禁用")

        return {
            "access_token": create_access_token(user_id),
            "refresh_token": create_refresh_token(user_id),
            "token_type": "bearer",
        }

    # 私有工具
    async def _exists(self, field, value) -> bool:
        res = await self.db.execute(select(User).where(field == value))
        return res.scalar_one_or_none() is not None

    async def _get_user_by_email(self, email: str) -> User:
        res = await self.db.execute(select(User).where(User.email == email))
        user = res.scalar_one_or_none()
        if not user:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "用户不存在")
        return user
