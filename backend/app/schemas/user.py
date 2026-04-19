"""
用户资料相关 Pydantic V2 Schema
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, EmailStr, model_validator


class UserProfile(BaseModel):
    id: int
    username: str
    email: EmailStr
    display_name: str
    avatar_color: str
    bio: str
    is_verified: bool
    total_detections: int
    created_at: datetime
    last_login: Optional[datetime]

    model_config = {"from_attributes": True}


class UpdateProfileRequest(BaseModel):
    display_name: Optional[str] = Field(None, max_length=100)
    bio: Optional[str] = Field(None, max_length=500)
    avatar_color: Optional[str] = Field(None, pattern=r"^#[0-9a-fA-F]{6}$")


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=8)
    confirm_password: str

    @model_validator(mode="after")
    def passwords_match(self) -> "ChangePasswordRequest":
        if self.new_password != self.confirm_password:
            raise ValueError("两次输入的密码不一致")
        return self


class UserStatsResponse(BaseModel):
    total_detections: int
    hateful_count: int
    non_hateful_count: int
    last_detection_at: Optional[datetime]

    model_config = {"from_attributes": True}
