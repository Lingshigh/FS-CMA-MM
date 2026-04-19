"""
ml/models/__init__.py
模型模块
"""
from .architecture import FSCMAMM, CrossModalAttention
from .losses import FocalLoss, label_smoothed_cross_entropy
from .baselines import BEARTResNet, CLIPZeroShot, SimpleLateFusion, SimpleEarlyFusion

__all__ = [
    # 核心模型
    "FSCMAMM",
    "CrossModalAttention",
    # 损失函数
    "FocalLoss",
    "label_smoothed_cross_entropy",
    # 基线模型
    "BEARTResNet",
    "CLIPZeroShot",
    "SimpleLateFusion",
    "SimpleEarlyFusion",
]
