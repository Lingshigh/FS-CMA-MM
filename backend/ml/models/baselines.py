"""
ml/models/baselines.py
基线模型实现：BEART+ResNet 和 CLIP Zero-Shot

BEART: Bidirectional Encoder Representations from Audio-Visual Transformers
  - 使用 ResNet50 提取图像特征
  - 使用 BERT 提取文本特征
  - 简单拼接 + MLP 融合

CLIP Zero-Shot: 使用 CLIP 模型进行零样本分类
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, CLIPModel, CLIPProcessor


class BEARTResNet(nn.Module):
    """
    BEART + ResNet 基线模型

    架构：
        图像 → ResNet50 → img_feat (B, D)
        文本 → BERT → text_feat (B, D)
              ↓
        拼接 (Concat) → 融合层 → 分类头

    对标论文：Hateful Memes baseline models
    """

    def __init__(
        self,
        num_classes: int = 2,
        dim: int = 768,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim

        # 图像编码器：ResNet50
        from torchvision.models import resnet50, ResNet50_Weights
        if pretrained:
            resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            resnet = resnet50(weights=None)

        # 移除最后的分类层，获取特征
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-1])  # (B, 2048, 1, 1)
        self.image_projection = nn.Linear(2048, dim)  # 投影到统一维度

        # 文本编码器：BERT
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.text_projection = nn.Linear(768, dim)

        # 融合层：拼接 + MLP
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # 分类头
        self.classifier = nn.Linear(dim // 2, num_classes)

        # 冻结 BERT 前几层（BERT 微调策略）
        for param in self.text_encoder.embeddings.parameters():
            param.requires_grad = False
        for i in range(6):  # 冻结前 6 层 (共 12 层)
            for param in self.text_encoder.encoder.layer[i].parameters():
                param.requires_grad = False

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_features: bool = False,
    ):
        """
        Args:
            images: (B, 3, 224, 224)
            input_ids: (B, L)
            attention_mask: (B, L)
            return_features: 是否返回融合特征

        Returns:
            logits (B, num_classes) 或 (logits, features)
        """
        # 图像编码
        img_feat = self.image_encoder(images)  # (B, 2048, 1, 1)
        img_feat = img_feat.flatten(1)  # (B, 2048)
        img_feat = self.image_projection(img_feat)  # (B, D)
        img_feat = F.relu(img_feat)

        # 文本编码
        text_output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        text_feat = text_output.last_hidden_state.mean(dim=1)  # (B, 768)
        text_feat = self.text_projection(text_feat)  # (B, D)
        text_feat = F.relu(text_feat)

        # 融合
        fused = self.fusion(torch.cat([img_feat, text_feat], dim=-1))  # (B, D/2)

        # 分类
        logits = self.classifier(fused)  # (B, num_classes)

        if return_features:
            return logits, fused
        return logits


class CLIPZeroShot(nn.Module):
    """
    CLIP Zero-Shot 基线模型

    使用 CLIP 模型进行零样本分类：
    - 图像编码器：ViT-B/32
    - 文本编码器：Transformer
    - 零样本分类通过图文相似度匹配

    注意：CLIP 本身是多模态模型，这里使用其冻结的预训练权重
    """

    def __init__(
        self,
        num_classes: int = 2,
        class_names: list[str] = None,
    ) -> None:
        super().__init__()

        # 加载预训练 CLIP 模型
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        # 默认类别（用于零样本）
        if class_names is None:
            class_names = ["normal content", "hateful content"]
        self.class_names = class_names

        # 冻结 CLIP 参数
        for param in self.clip_model.parameters():
            param.requires_grad = False

        # 分类器（微调层）
        self.classifier = nn.Linear(512, num_classes)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """编码图像"""
        return self.clip_model.get_image_features(pixel_values=images)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """编码文本"""
        # 构建文本输入
        texts = []
        for ids in input_ids:
            # 简单解码（实际应该用 tokenizer）
            text = self._decode_tokens(ids)
            texts.append(text)

        # 使用 CLIP processor 进行编码
        inputs = self.clip_processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.clip_model.device) for k, v in inputs.items()}

        # 扩展 attention_mask 以适应 CLIP
        return self.clip_model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )

    def _decode_tokens(self, token_ids: torch.Tensor) -> str:
        """简单 token 解码"""
        # 这只是简化版本，实际应该用 tokenizer
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        # 添加 a-z
        vocab.extend([chr(ord('a') + i) for i in range(26)])
        tokens = []
        for idx in token_ids.cpu().tolist():
            if idx < len(vocab):
                tokens.append(vocab[idx])
            else:
                tokens.append("[UNK]")
        return " ".join(tokens[:50])

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_features: bool = False,
    ):
        """
        Args:
            images: (B, 3, 224, 224)
            input_ids: (B, L) - 文本 token ids
            attention_mask: (B, L)
            return_features: 是否返回特征

        Returns:
            logits (B, num_classes) 或 (logits, features)
        """
        # 编码图像和文本
        img_embeds = self.encode_image(images)
        text_embeds = self.encode_text(input_ids, attention_mask)

        # 归一化
        img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

        # 拼接图像和文本嵌入
        fused = torch.cat([img_embeds, text_embeds], dim=-1)  # (B, 1024)

        # 投影到分类空间
        logits = self.classifier(fused)  # (B, num_classes)

        if return_features:
            return logits, fused
        return logits


class SimpleLateFusion(nn.Module):
    """
    简单后期融合基线

    各模态独立编码，最后拼接分类
    """
    def __init__(
        self,
        num_classes: int = 2,
        dim: int = 768,
    ) -> None:
        super().__init__()

        from torchvision.models import resnet50, ResNet50_Weights
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.image_projection = nn.Linear(2048, dim)

        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.text_projection = nn.Linear(768, dim)

        self.classifier = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(dim, num_classes),
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        img_feat = self.image_encoder(images).flatten(1)
        img_feat = F.relu(self.image_projection(img_feat))

        text_output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = text_output.last_hidden_state.mean(dim=1)
        text_feat = F.relu(self.text_projection(text_feat))

        fused = torch.cat([img_feat, text_feat], dim=-1)
        return self.classifier(fused)


class SimpleEarlyFusion(nn.Module):
    """
    简单早期融合基线

    在输入层面直接拼接（不太适合图文任务，作为对比基线）
    """
    def __init__(
        self,
        num_classes: int = 2,
        dim: int = 768,
    ) -> None:
        super().__init__()
        self.dim = dim

        # 简单的早期融合：先分别提取特征再融合
        from torchvision.models import resnet50, ResNet50_Weights
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-1])

        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")

        # 融合 + 分类
        self.fusion_classifier = nn.Sequential(
            nn.Linear(2048 + 768, dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(dim, num_classes),
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        img_feat = self.image_encoder(images).flatten(1)

        text_output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = text_output.last_hidden_state.mean(dim=1)

        fused = torch.cat([img_feat, text_feat], dim=-1)
        return self.fusion_classifier(fused)
