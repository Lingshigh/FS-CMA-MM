from __future__ import annotations

import base64
from fastapi import APIRouter, UploadFile, File, Form, Depends
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas.detection import DetectionRequest, DetectionResponse
from app.services.detection_service import DetectionService
from app.database import get_db
from app.models.user import User
from app.core.dependencies import get_current_user_optional


router = APIRouter(prefix="/detection", tags=["Detection"])
service = DetectionService()


class TextOnlyRequest(BaseModel):
    text: str


@router.post("/detect", response_model=DetectionResponse)
async def detect(
    payload: DetectionRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User | None = Depends(get_current_user_optional),
) -> DetectionResponse:
    """检测文本和/或图片内容（支持URL和base64）"""
    result = await service.detect(payload)
    if current_user:
        current_user.total_detections += 1
        await db.flush()
    return result


@router.post("/upload", response_model=DetectionResponse)
async def detect_upload(
    text: str = Form(default="", description="关联文本内容（可选）"),
    image_file: UploadFile = File(None, description="上传的图片文件（可选）"),
    db: AsyncSession = Depends(get_db),
    current_user: User | None = Depends(get_current_user_optional),
) -> DetectionResponse:
    """
    通过文件上传进行检测

    支持图片文件上传和文本输入，自动将图片转换为base64格式调用检测服务。
    """
    # 构建检测请求
    request_data = {"text": text}

    if image_file and image_file.content_type and image_file.content_type.startswith("image/"):
        # 读取文件内容并转换为base64
        contents = await image_file.read()
        image_base64 = base64.b64encode(contents).decode("utf-8")
        request_data["image_base64"] = image_base64

    # 创建检测请求对象
    detection_request = DetectionRequest(**request_data)

    # 调用检测服务
    result = await service.detect(detection_request)
    if current_user:
        current_user.total_detections += 1
        await db.flush()
    return result


@router.post("/text-only", response_model=DetectionResponse)
async def detect_text_only(
    payload: TextOnlyRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User | None = Depends(get_current_user_optional),
) -> DetectionResponse:
    """仅检测文本内容（无图片）"""
    request_data = {"text": payload.text}
    detection_request = DetectionRequest(**request_data)
    result = await service.detect(detection_request)
    if current_user:
        current_user.total_detections += 1
        await db.flush()
    return result
