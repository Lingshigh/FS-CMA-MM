from __future__ import annotations

from datetime import datetime
from typing import Optional, List

from pydantic import BaseModel, Field


class DetectionRequest(BaseModel):
    text: str = Field(default="", max_length=5000, description="文本内容，可以为空")
    image_base64: Optional[str] = Field(default=None, description="Base64编码的图片数据")
    image_url: Optional[str] = Field(default=None, description="图片URL地址")


class AttentionWeights(BaseModel):
    text_to_image: List[float]
    image_to_text: List[float]


class DetectionResult(BaseModel):
    label: str
    label_cn: str
    confidence: float
    hateful_prob: float
    non_hateful_prob: float
    attention_weights: Optional[AttentionWeights] = None
    processing_time_ms: float
    timestamp: datetime


class DetectionResponse(BaseModel):
    request_id: str
    input_text: str
    has_image: bool
    result: DetectionResult


class DetectionHistoryItem(BaseModel):
    request_id: str
    label: str
    confidence: float
    created_at: datetime
