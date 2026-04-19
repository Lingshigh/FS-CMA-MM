"""
ml/models/architecture.py
FS-CMA-MM 模型架构定义
支持多语言文本编码器：中文、英文、多语言
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossModalAttention(nn.Module):
    """
    跨模态注意力模块（带残差连接 + LayerNorm）。
    使用多头注意力将 query 模态与 key/value 模态对齐，
    输出 query 维度不变，并附带注意力权重（用于可视化）。

    Args:
        dim:      特征维度（默认 768，与 BERT/ViT 对齐）
    """

    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (B, Lq, D)
            key:   (B, Lk, D)
            value: (B, Lk, D)

        Returns:
            out:          (B, Lq, D) — 残差 + 归一化后输出
            attn_weights: (B, Lq, Lk) — 注意力权重
        """
        attn_out, attn_weights = self.attn(query, key, value)
        return self.norm(attn_out + query), attn_weights


def _load_text_encoder(encoder_type: str, config: dict):
    """
    根据配置加载多语言文本编码器

    Args:
        encoder_type: 编码器类型标识
        config: 完整配置字典

    Returns:
        文本编码器模型
    """
    # 获取编码器配置
    from ..config import TEXT_ENCODER_MODELS, get_text_encoder_config
    encoder_config = get_text_encoder_config(config)
    model_name = encoder_config["model"]

    print(f"[TEXT_ENCODER] 加载文本编码器: {model_name}")

    # 根据模型类型加载
    if "xlm-roberta" in model_name:
        from transformers import XLMRobertaModel
        return XLMRobertaModel.from_pretrained(model_name, local_files_only=True)
    elif "hfl/chinese" in model_name:
        from transformers import BertModel
        return BertModel.from_pretrained(model_name, local_files_only=True)
    elif "multilingual" in model_name:
        from transformers import BertModel
        return BertModel.from_pretrained(model_name, local_files_only=True)
    elif "distilbert" in model_name:
        from transformers import DistilBertModel
        return DistilBertModel.from_pretrained(model_name, local_files_only=True)
    else:
        # 默认使用 BERT
        from transformers import BertModel
        return BertModel.from_pretrained(model_name, local_files_only=True)


class FSCMAMM(nn.Module):
    """
    Few-Shot Cross-Modal Attention Multimodal Model (FS-CMA-MM)
    架构：
        图像 → ViT encoder → img_feat (B, 1, D)
        文本 → 多语言 encoder → text_feat (B, L, D)
              ↓                  ↓
        跨模态注意力 (双向)
              ↓                  ↓
        池化 → 拼接 → 融合层 → 分类头 → logits

    支持的文本编码器：
        - bert-base-uncased (英文)
        - bert-base-multilingual-cased (多语言，含中文)
        - xlm-roberta-base (XLM-RoBERTa，推荐)
        - hfl/chinese-roberta-wwm-ext (中文专用)

    Args:
        num_classes:         分类数（默认 2：仇恨 / 正常）
        dim:                 特征维度（默认 768）
        use_cross_attention: 是否启用跨模态注意力（消融实验用）
        config:              配置字典
    """

    def __init__(
        self,
        num_classes: int = 2,
        dim: int = 768,
        use_cross_attention: bool = True,
        config: dict = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_cross_attention = use_cross_attention
        self.config = config or {}

        # ── 图像编码器（ViT）────────────────────────────────────────────
        if self.config.get("use_lightweight_model", False):
            # 轻量选择：减小depth和mlp_dim
            vit_depth = 4    # 原始6 → 4
            vit_mlp = 1024  # 原始2048 → 1024
        else:
            vit_depth = 6
            vit_mlp = 2048

        from vit_pytorch import ViT
        self.image_encoder = ViT(
            image_size=224,
            patch_size=16,
            num_classes=dim,     # 输出维度与文本编码器对齐
            dim=dim,
            depth=vit_depth,     # 可调深度
            heads=8,
            mlp_dim=vit_mlp,     # 可调MLP维度
            channels=3,
            dropout=0.1,
            emb_dropout=0.1,
        )

        # ── 多语言文本编码器 ─────────────────────────────────────────────
        encoder_type = self.config.get("text_encoder_type", "xlm-roberta")
        self.text_encoder = _load_text_encoder(encoder_type, self.config)

        # 全量微调文本编码器
        for param in self.text_encoder.parameters():
            param.requires_grad = True

        # ── 跨模态注意力（双向）─────────────────────────────────────────
        if self.use_cross_attention:
            self.cross_attn_t2i = CrossModalAttention(dim)  # 文本 → 图像
            self.cross_attn_i2t = CrossModalAttention(dim)  # 图像 → 文本

        # ── 特征融合层 ───────────────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        # ── 分类头 ───────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),  # 优化：从 0.1 提升到 0.2，减少过拟合
            nn.Linear(dim // 2, num_classes),
        )

        # 打印编码器信息
        encoder_config = self.config.get("text_encoder_type", "xlm-roberta")
        print(f"[MODEL] 文本编码器类型: {encoder_config}")

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False,
        return_features: bool = False,
    ):
        """
        Args:
            images:           (B, 3, 224, 224)
            input_ids:        (B, L)
            attention_mask:    (B, L)
            return_attention: 若 True，额外返回注意力权重元组（可视化用）
            return_features:  若 True，额外返回融合特征向量（t-SNE 用）

        Returns:
            logits (B, num_classes) — 默认
            logits, fused          — return_features=True
            logits, (attn_t2i, attn_i2t) — return_attention=True
        """
        # 编码
        # ViT 输出: (B, dim) 因为 num_classes=dim
        # unsqueeze(1) -> (B, 1, D) 用于跨模态注意力（图像特征作为序列）
        img_feat = self.image_encoder(images).unsqueeze(1)         # (B, 1, D)
        text_feat = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state                                          # (B, L, D)

        # 跨模态注意力
        if self.use_cross_attention:
            text_att, attn_t2i = self.cross_attn_t2i(text_feat, img_feat, img_feat)
            img_att, attn_i2t = self.cross_attn_i2t(img_feat, text_feat, text_feat)
            text_pool = text_att.mean(dim=1)     # (B, D)
            img_pool = img_att.squeeze(1)       # (B, D)
        else:
            text_pool = text_feat.mean(dim=1)
            img_pool = img_feat.squeeze(1)
            attn_t2i = attn_i2t = None

        # 融合 + 分类
        fused = self.fusion(torch.cat([text_pool, img_pool], dim=-1))  # (B, D)
        logits = self.classifier(fused)                                  # (B, C)

        if return_features:
            return logits, fused
        if return_attention:
            return logits, (attn_t2i, attn_i2t)
        return logits
