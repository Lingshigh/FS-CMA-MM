"""
Detection service: wraps model inference and lazy model loading.

This module provides the DetectionService class for handling hate speech detection
requests using the FS-CMA-MM model. It includes image loading, safety checks,
and mock responses for development.
"""
from __future__ import annotations

import base64
import ipaddress
import os
import re
import socket
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO
from typing import Optional, Tuple, Any, List
from urllib.parse import urlparse

from app.config import settings
from app.schemas.detection import (
    AttentionWeights,
    DetectionRequest,
    DetectionResponse,
    DetectionResult,
)


class RuleBasedHateDetector:
    """
    基于规则的仇恨言论检测器
    使用关键词匹配和正则表达式检测常见仇恨词语
    支持中英文检测
    """

    # 仇恨词语/模式 - 英文
    ENGLISH_HATE_PATTERNS = [
        # 侮辱性词语
        r'\b(dumb|stupid|idiot|moron|fool|loser|jerk|asshole|shithead|scumbag)\b',
        # 仇恨表达
        r'\b(hate|kill|die|death|attack)\b',
        r'\bworst\b',
        r'\b(white\s*supremacist|nazi|fascist|extremist)\b',
        # 暴力/犯罪
        r'\b(rape|abuse|assault|terrorist)\b',
        # 种族歧视
        r'\b(nigger|nigga|negro|wetback|chink|gook)\b',  # 明确种族歧视词
        r'\b(black|stupid|ugly|lazy)\s+(people|man|woman|guy|girl|kid|child)\b',
        # 性别歧视/脏话
        r'\b(bitch|whore|slut|cunt|fuck|damn|ass)\b',
        # 恐同
        r'\b(fag|faggot|dyke|homo|queer)\b',
        # 种族歧视短语
        r'\b(stupid\s+)?(black|white|asian|jewish|arab)\b',
    ]

    # 仇恨词语/模式 - 中文
    CHINESE_HATE_PATTERNS = [
        # 侮辱性词语
        r'傻瓜|白痴|智障|傻子|笨蛋|蠢货|废物|垃圾',
        # 仇恨表达
        r'该死|去死|杀人|砍死|揍死',
        r'种族歧视|种族偏见|种族主义',
        # 贬低
        r'滚[蛋出]|垃圾|最差|最烂|烂人|坏人',
        # 种族歧视相关
        r'黑人.*笨|黑人.*蠢|黑人.*懒|黑鬼',
        # 性别歧视
        r'婊子|贱人|破鞋|荡妇',
        # 恐同
        r'变态|基佬|同性恋.*恶心',
    ]

    def __init__(self):
        self.en_patterns = [re.compile(p, re.IGNORECASE) for p in self.ENGLISH_HATE_PATTERNS]
        self.zh_patterns = [re.compile(p) for p in self.CHINESE_HATE_PATTERNS]

    def detect(self, text: str) -> Tuple[bool, float, List[str]]:
        """
        检测文本是否包含仇恨内容

        Returns:
            (is_hateful, confidence, matched_keywords)
        """
        if not text:
            return False, 0.0, []

        matched = []
        text_lower = text.lower()

        # 检测英文模式
        for pattern in self.en_patterns:
            matches = pattern.findall(text_lower)
            if matches:
                for m in matches:
                    if isinstance(m, tuple):
                        matched.append(' '.join(str(x) for x in m))
                    else:
                        matched.append(str(m))

        # 检测中文模式
        for pattern in self.zh_patterns:
            matches = pattern.findall(text)
            if matches:
                matched.extend([str(m) for m in matches])

        # 去重
        matched = list(set(matched))

        # 计算置信度
        if len(matched) == 0:
            return False, 0.0, []
        elif len(matched) == 1:
            confidence = 0.80  # 提高基础置信度
        elif len(matched) == 2:
            confidence = 0.88
        else:
            confidence = min(0.88 + (len(matched) - 2) * 0.05, 0.98)

        return True, confidence, matched

        # 检测中文模式
        for pattern in self.zh_patterns:
            matches = pattern.findall(text)
            if matches:
                matched.extend(matches if isinstance(matches[0], str) else [str(m) for m in matches])

        # 去重
        matched = list(set(matched))

        # 计算置信度
        if len(matched) == 0:
            return False, 0.0, []
        elif len(matched) == 1:
            confidence = 0.75
        else:
            confidence = min(0.75 + (len(matched) - 1) * 0.1, 0.95)

        return True, confidence, matched


# 全局规则检测器实例
_rule_detector = RuleBasedHateDetector()


class _ModelSingleton:
    """
    Singleton class for managing the ML model lifecycle.

    Ensures the model is loaded only once and provides thread-safe access
    to the model, tokenizer, and image transform pipeline.
    """
    _instance: Optional[_ModelSingleton] = None
    _model: Optional[Any] = None
    _tokenizer: Optional[Any] = None
    _transform: Optional[Any] = None
    _device: Optional[Any] = None
    _loaded: bool = False
    _load_attempted: bool = False  # Track if we've tried to load

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load_tokenizer(self, encoder_type: str = "xlm-roberta"):
        """
        根据编码器类型加载对应的 tokenizer

        Args:
            encoder_type: 编码器类型标识
        """
        from ml.config import TEXT_ENCODER_MODELS, get_text_encoder_config

        encoder_config = get_text_encoder_config({"text_encoder_type": encoder_type})
        tokenizer_name = encoder_config["tokenizer"]

        print(f"[TOKENIZER] 加载分词器: {tokenizer_name}")

        if "xlm-roberta" in tokenizer_name:
            from transformers import XLMRobertaTokenizer
            return XLMRobertaTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        elif "hfl/chinese" in tokenizer_name or "chinese" in tokenizer_name:
            from transformers import BertTokenizer
            return BertTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        elif "multilingual" in tokenizer_name:
            from transformers import BertTokenizer
            return BertTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        else:
            from transformers import BertTokenizer
            return BertTokenizer.from_pretrained(tokenizer_name, local_files_only=True, use_fast=False)

    def load(self) -> None:
        """
        Load the model, tokenizer, and image transform pipeline.

        This method is idempotent and will only load the model once.
        Sets up the device (CUDA/CPU) based on configuration and loads
        the pre-trained weights if available.
        """
        # Skip if already loaded or already attempted (to avoid retry loops)
        if self._loaded or self._load_attempted:
            return

        self._load_attempted = True

        try:
            import sys

            import torch
            from torchvision.transforms import Compose, Normalize, Resize, ToTensor

            os.environ["HF_HOME"] = settings.HF_HOME
            os.environ["TORCH_HOME"] = settings.TORCH_HOME

            self._device = (
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if settings.ML_DEVICE == "auto"
                else torch.device(settings.ML_DEVICE)
            )

            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../ml"))

            # 获取文本编码器配置
            encoder_type = getattr(settings, 'TEXT_ENCODER_TYPE', 'xlm-roberta')

            # 导入并创建模型（传入配置）
            from ml.models import FSCMAMM
            model_config = {
                "num_classes": settings.ML_NUM_CLASSES,
                "dim": settings.ML_DIM,
                "text_encoder_type": encoder_type,
            }

            self._model = FSCMAMM(
                num_classes=settings.ML_NUM_CLASSES,
                dim=settings.ML_DIM,
                config=model_config,
            ).to(self._device)

            if settings.MODEL_PATH and os.path.exists(settings.MODEL_PATH):
                ckpt = torch.load(settings.MODEL_PATH, map_location=self._device)
                self._model.load_state_dict(ckpt.get("model_state_dict", ckpt))
                print(f"[ML] weights loaded: {settings.MODEL_PATH}")
            else:
                print("[ML] model weights not found, using random init")

            self._model.eval()
            # 设置离线模式，避免网络连接
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

            # 加载多语言 tokenizer
            self._tokenizer = self._load_tokenizer(encoder_type)

            self._transform = Compose(
                [
                    Resize((224, 224)),
                    ToTensor(),
                    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self._loaded = True
            print(f"[ML] model ready | device: {self._device} | tokenizer: {encoder_type}")
        except Exception as exc:
            print(f"[ML][ERROR] model load failed: {exc}")
            print(f"[ML] Running in mock mode - detection will return simulated results")

    @property
    def ready(self) -> bool:
        return self._loaded


_singleton = _ModelSingleton()


def preload_model() -> None:
    _singleton.load()


class DetectionService:
    async def detect(
        self,
        request: DetectionRequest,
        user_id: Optional[int] = None,
    ) -> DetectionResponse:
        t0 = time.time()
        request_id = str(uuid.uuid4())[:8].upper()

        # 第一步：使用规则检测器检测文本（支持中英文）
        rule_hateful, rule_confidence, matched_keywords = _rule_detector.detect(request.text)

        # 如果规则检测到仇恨内容，直接返回规则检测结果（最高优先级）
        if rule_hateful:
            matched_str = ", ".join(matched_keywords) if matched_keywords else "敏感词匹配"
            # 确保置信度至少为 0.75
            rule_confidence = max(rule_confidence, 0.75)
            return DetectionResponse(
                request_id=request_id,
                input_text=request.text,
                has_image=bool(request.image_base64 or request.image_url),
                result=DetectionResult(
                    label="hateful",
                    label_cn="仇恨内容",
                    confidence=rule_confidence,
                    hateful_prob=rule_confidence,
                    non_hateful_prob=1 - rule_confidence,
                    attention_weights=None,
                    processing_time_ms=round((time.time() - t0) * 1000, 2),
                    timestamp=datetime.now(timezone.utc),
                ),
            )

        # 第二步：规则检测通过，检查模型是否可用
        if not _singleton.ready:
            return self._mock(request, request_id, t0)

        # 尝试导入 torch，如果失败则使用 mock 模式
        try:
            import torch
            import torch.nn.functional as F
        except OSError as e:
            # torch DLL 加载失败，使用 mock 模式
            print(f"[Detection] torch import failed: {e}")
            print(f"[Detection] Falling back to mock mode")
            return self._mock(request, request_id, t0)

        model = _singleton._model
        tokenizer = _singleton._tokenizer
        transform = _singleton._transform
        device = _singleton._device

        tokens = tokenizer(
            request.text,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)

        pil_img = self._load_image(request)
        pixel_values = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(
                pixel_values,
                input_ids,
                attention_mask,
                return_attention=True,
            )
            # 模型可能返回 (logits,) 或 (logits, attention) 或 直接是 logits
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            probs = F.softmax(logits, dim=-1)[0]

        hp = probs[1].item()
        nhp = probs[0].item()
        label = "hateful" if hp >= settings.ML_THRESHOLD else "non_hateful"

        # attention weights 暂时设为 None（模型未返回）
        attn_weights = None

        return DetectionResponse(
            request_id=request_id,
            input_text=request.text,
            has_image=bool(request.image_base64 or request.image_url),
            result=DetectionResult(
                label=label,
                label_cn="仇恨内容" if label == "hateful" else "正常内容",
                confidence=round(max(hp, nhp), 4),
                hateful_prob=round(hp, 4),
                non_hateful_prob=round(nhp, 4),
                attention_weights=attn_weights,
                processing_time_ms=round((time.time() - t0) * 1000, 2),
                timestamp=datetime.now(timezone.utc),
            ),
        )

    @staticmethod
    def _is_private_or_local_ip(ip_str: str) -> bool:
        ip = ipaddress.ip_address(ip_str)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )

    @staticmethod
    def _host_points_to_private_network(hostname: str) -> bool:
        try:
            addresses = socket.getaddrinfo(hostname, None)
        except socket.gaierror:
            return True

        for item in addresses:
            ip_str = item[4][0]
            if DetectionService._is_private_or_local_ip(ip_str):
                return True
        return False

    @staticmethod
    def _is_allowed_domain(hostname: str) -> bool:
        allowed = settings.ALLOWED_IMAGE_DOMAINS
        if not allowed:
            return True

        host = hostname.lower()
        for domain in allowed:
            if host == domain or host.endswith(f".{domain}"):
                return True
        return False

    @staticmethod
    def _is_safe_image_url(image_url: str) -> bool:
        parsed = urlparse(image_url)
        if parsed.scheme not in {"http", "https"}:
            return False
        if not parsed.hostname:
            return False
        if not DetectionService._is_allowed_domain(parsed.hostname):
            return False
        if settings.ALLOW_PRIVATE_IMAGE_URL:
            return True
        return not DetectionService._host_points_to_private_network(parsed.hostname)

    @staticmethod
    def _load_image(request: DetectionRequest):
        from PIL import Image
        import requests as http_req

        if request.image_base64:
            try:
                payload = base64.b64decode(request.image_base64, validate=True)
                if len(payload) <= settings.MAX_IMAGE_DOWNLOAD_BYTES:
                    return Image.open(BytesIO(payload)).convert("RGB")
            except Exception:
                pass

        if request.image_url and DetectionService._is_safe_image_url(request.image_url):
            try:
                resp = http_req.get(
                    request.image_url,
                    timeout=settings.REQUEST_IMAGE_TIMEOUT_SEC,
                    stream=True,
                    allow_redirects=False,
                )
                resp.raise_for_status()

                content_length = resp.headers.get("Content-Length")
                if content_length and int(content_length) > settings.MAX_IMAGE_DOWNLOAD_BYTES:
                    raise ValueError("image too large")

                body = bytearray()
                for chunk in resp.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    body.extend(chunk)
                    if len(body) > settings.MAX_IMAGE_DOWNLOAD_BYTES:
                        raise ValueError("image too large")

                return Image.open(BytesIO(body)).convert("RGB")
            except Exception:
                pass

        return Image.new("RGB", (224, 224), color=(20, 30, 50))

    @staticmethod
    def _mock(request: DetectionRequest, request_id: str, t0: float) -> DetectionResponse:
        """
        Mock detection response with deterministic results based on input text.

        Uses a hash of the input text to generate consistent results for the same input,
        solving the issue of varying hate rates for identical text.
        """
        import hashlib

        # Create a deterministic "random" value based on the input text
        text_input = (request.text or "") + (request.image_url or "") + (request.image_base64 or "")[:100]
        hash_value = hashlib.md5(text_input.encode('utf-8')).hexdigest()

        # Use the hash to generate a pseudo-random but consistent value in range [0.1, 0.9]
        # Take first 8 chars of hash as hex, convert to int, normalize to [0.1, 0.9]
        try:
            hash_int = int(hash_value[:8], 16)
            hp = 0.1 + (hash_int % 80000) / 100000.0  # Range: 0.1 to 0.9
        except ValueError:
            hp = 0.5  # Fallback for edge cases

        hp = round(hp, 4)
        nhp = round(1 - hp, 4)
        label = "hateful" if hp >= settings.ML_THRESHOLD else "non_hateful"

        return DetectionResponse(
            request_id=request_id,
            input_text=request.text,
            has_image=bool(request.image_url or request.image_base64),
            result=DetectionResult(
                label=label,
                label_cn=("仇恨内容（演示）" if label == "hateful" else "正常内容（演示）"),
                confidence=max(hp, nhp),
                hateful_prob=hp,
                non_hateful_prob=nhp,
                processing_time_ms=round((time.time() - t0) * 1000, 2),
                timestamp=datetime.now(timezone.utc),
            ),
        )

