"""
ml/models/losses.py
损失函数定义
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def label_smoothed_cross_entropy(pred: torch.Tensor, target: torch.Tensor, smoothing: float = 0.1) -> torch.Tensor:
    """
    标签平滑交叉熵损失。
    通过对目标标签进行平滑处理，减少模型对预测的过度自信，提高泛化能力。

    Args:
        pred:      模型输出的 logits (B, C)
        target:    目标类别索引 (B,)
        smoothing: 平滑因子，默认 0.1

    Returns:
        平均损失标量
    """
    n_classes = pred.size(1)
    log_preds = F.log_softmax(pred, dim=1)
    # 平滑损失：均匀分布在所有类别上
    smooth_loss = -log_preds.sum(dim=1) * smoothing / n_classes
    # NLL 损失：只在正确类别上计算
    nll = F.nll_loss(log_preds, target, reduction='none')
    # 组合两者
    loss = smooth_loss + nll * (1 - smoothing)
    return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in hate speech detection.

    通过降低易分类样本的权重，使模型更关注难分类的样本。
    对于仇恨言论数据集这种类别不平衡场景特别有效。

    公式: FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: 权重因子，默认 1.0
        gamma: 聚焦因子，默认 2.0。越大越关注难分类样本
    """

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   模型输出的 logits (B, C)
            target: 目标类别索引 (B,)

        Returns:
            平均损失标量
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        # p_t: 正确类别的概率
        pt = torch.exp(-ce_loss)
        # focal_weight: (1 - p_t)^gamma
        focal_weight = (1 - pt) ** self.gamma
        # 应用 alpha 权重和 focal_weight
        focal_loss = self.alpha * focal_weight * ce_loss
        return focal_loss.mean()
