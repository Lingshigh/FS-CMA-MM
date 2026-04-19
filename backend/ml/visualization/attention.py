"""
ml/visualization/attention.py
注意力可视化器

跨模态注意力可视化：
- Text→Image: 每个文本token对图像patch的注意力
- Image→Text: 每个图像patch对文本token的注意力
- 添加CLS token可视化和多头注意力聚合分析
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from ..models import FSCMAMM


class AttentionVisualizer:
    """
    注意力权重热图可视化。
    支持多种可视化模式：
    1. 跨模态注意力热图 (Text↔Image)
    2. 文本token注意力分布
    3. 图像patch注意力空间分布
    4. 多头注意力聚合分析
    """

    def __init__(self, save_dir: str) -> None:
        self.save_dir = os.path.join(save_dir, "attention_visualization")
        os.makedirs(self.save_dir, exist_ok=True)
        self.tokenizer = BertTokenizer.from_pretrained(
            "bert-base-uncased",
            local_files_only=True
        )

    def visualize(
        self,
        model: FSCMAMM,
        dataloader: DataLoader,
        device: torch.device,
        num_samples: int = 3,
        max_text_len: int = 50,
    ) -> None:
        """
        从 dataloader 取一个 batch，绘制注意力热图。

        Args:
            model: FSCMAMM 模型
            dataloader: 数据加载器
            device: 计算设备
            num_samples: 可视化样本数
            max_text_len: 文本token显示的最大长度（避免过于密集）
        """
        model.eval()

        with torch.no_grad():
            batch = next(iter(dataloader))
            batch = {k: v.to(device) for k, v in batch.items()}

            _, (attn_t2i, attn_i2t) = model(
                batch["pixel_values"][:num_samples],
                batch["input_ids"][:num_samples],
                batch["attention_mask"][:num_samples],
                return_attention=True,
            )

            # 获取文本token
            input_ids = batch["input_ids"][:num_samples].cpu()

            # 1. 跨模态注意力热图
            self._plot_crossmodal_heatmap(
                attn_t2i, attn_i2t, input_ids,
                num_samples, max_text_len
            )

            # 2. 文本token注意力分布（哪些词被图像关注最多）
            self._plot_token_attention(
                attn_t2i, attn_i2t, input_ids,
                num_samples, max_text_len
            )

            # 3. 图像patch注意力空间分布
            self._plot_patch_attention(
                attn_t2i, attn_i2t,
                num_samples
            )

            # 4. 多头注意力分析
            self._plot_multihead_analysis(
                attn_t2i, attn_i2t, input_ids,
                num_samples
            )

    def _decode_tokens(self, token_ids: torch.Tensor, max_len: int = 50) -> list:
        """将token ids转换为可读文本"""
        tokens = []
        for ids in token_ids[:max_len]:
            if isinstance(ids, torch.Tensor):
                ids = ids.item()
            if ids == 0 or ids == 101 or ids == 102:  # [PAD], [CLS], [SEP]
                continue
            token = self.tokenizer.decode([ids])
            if token not in ["[PAD]", "[CLS]", "[SEP]", "[UNK]"]:
                tokens.append(token)
        return tokens if tokens else ["[valid tokens]"]

    def _plot_crossmodal_heatmap(
        self,
        attn_t2i: torch.Tensor,
        attn_i2t: torch.Tensor,
        input_ids: torch.Tensor,
        num_samples: int,
        max_text_len: int,
    ) -> None:
        """绘制跨模态注意力热图"""
        fig, axes = plt.subplots(num_samples, 2, figsize=(16, 5 * num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle("Cross-Modal Attention Heatmaps\n"
                    "Text Tokens (rows) ↔ Image Patches (columns)",
                    fontsize=14, fontweight="bold", y=1.02)

        for i in range(num_samples):
            # Text → Image: shape (Lq=seq_len, Lk=197 patches)
            t2i = attn_t2i[i].cpu().numpy()

            # Image → Text: shape (Lq=197, Lk=seq_len)
            i2t = attn_i2t[i].cpu().numpy()

            # 获取有效token数
            valid_tokens = self._decode_tokens(input_ids[i], max_text_len)

            # === Text → Image 热图 ===
            # 对所有头取平均，然后对文本token维度取平均
            if t2i.ndim == 3:  # (num_heads, Lq, Lk)
                t2i_mean = t2i.mean(axis=0)  # (Lq, Lk)
            else:
                t2i_mean = t2i

            # 只显示部分token避免太密集
            t2i_show = t2i_mean[:len(valid_tokens), :64] if t2i_mean.shape[0] >= len(valid_tokens) else t2i_mean

            sns.heatmap(
                t2i_show,
                ax=axes[i, 0],
                cmap="YlOrRd",
                cbar=True,
                cbar_kws={"label": "Attention Score", "shrink": 0.8},
                xticklabels=False,
                yticklabels=False,
            )
            axes[i, 0].set_title(f"Sample {i+1}: Text→Image\n"
                                f"({len(valid_tokens)} tokens → 64 patches)",
                                fontsize=11, fontweight="bold")
            axes[i, 0].set_xlabel("Image Patches (64 shown)", fontsize=10)
            axes[i, 0].set_ylabel("Text Tokens", fontsize=10)

            # 添加token标注（每隔几个显示一个）
            if len(valid_tokens) > 0:
                step = max(1, len(valid_tokens) // 8)
                labels = [valid_tokens[j] if j < len(valid_tokens) else ""
                         for j in range(0, len(valid_tokens), step)]
                axes[i, 0].set_yticks([k * step for k in range(len(labels))])
                axes[i, 0].set_yticklabels(labels, fontsize=8, rotation=0)

            # === Image → Text 热图 ===
            if i2t.ndim == 3:
                i2t_mean = i2t.mean(axis=0)
            else:
                i2t_mean = i2t

            # 只显示部分patch避免太密集
            i2t_show = i2t_mean[:64, :len(valid_tokens)] if i2t_mean.shape[0] >= 64 else i2t_mean

            sns.heatmap(
                i2t_show.T,  # 转置使文本在x轴
                ax=axes[i, 1],
                cmap="Blues_r",
                cbar=True,
                cbar_kws={"label": "Attention Score", "shrink": 0.8},
                xticklabels=False,
                yticklabels=False,
            )
            axes[i, 1].set_title(f"Sample {i+1}: Image→Text\n"
                                f"(64 patches → {len(valid_tokens)} tokens)",
                                fontsize=11, fontweight="bold")
            axes[i, 1].set_xlabel("Image Patches (64 shown)", fontsize=10)
            axes[i, 1].set_ylabel("Text Tokens", fontsize=10)

            # 添加token标注
            if len(valid_tokens) > 0:
                step = max(1, len(valid_tokens) // 8)
                labels = [valid_tokens[j] if j < len(valid_tokens) else ""
                         for j in range(0, len(valid_tokens), step)]
                axes[i, 1].set_xticks([k * step for k in range(len(labels))])
                axes[i, 1].set_xticklabels(labels, fontsize=8, rotation=45, ha='right')

        plt.tight_layout()
        path = os.path.join(self.save_dir, "crossmodal_attention.png")
        plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"✓ 跨模态注意力热图已保存: {path}")

    def _plot_token_attention(
        self,
        attn_t2i: torch.Tensor,
        attn_i2t: torch.Tensor,
        input_ids: torch.Tensor,
        num_samples: int,
        max_text_len: int,
    ) -> None:
        """绘制每个文本token的注意力强度分布"""
        fig, axes = plt.subplots(num_samples, 2, figsize=(16, 4 * num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle("Token-Level Attention Distribution\n"
                    "Which tokens receive the most attention from the other modality",
                    fontsize=14, fontweight="bold", y=1.02)

        for i in range(num_samples):
            t2i = attn_t2i[i].cpu().numpy()
            i2t = attn_i2t[i].cpu().numpy()

            tokens = self._decode_tokens(input_ids[i], max_text_len)

            # Text → Image: 每个token对图像的平均注意力
            if t2i.ndim == 3:
                t2i_mean = t2i.mean(axis=(0, 2))  # 对头和patch取平均
            else:
                t2i_mean = t2i.mean(axis=1)

            # Image → Text: 每个token被图像关注的平均程度
            if i2t.ndim == 3:
                i2t_mean = i2t.mean(axis=(0, 1))  # 对头和patch取平均
            else:
                i2t_mean = i2t.mean(axis=0)

            # 归一化到百分比
            t2i_pct = t2i_mean / (t2i_mean.sum() + 1e-8) * 100
            i2t_pct = i2t_mean / (i2t_mean.sum() + 1e-8) * 100

            # 绘制柱状图
            x = np.arange(min(len(tokens), len(t2i_pct)))

            axes[i, 0].bar(x, t2i_pct[:len(x)], color="#e74c3c", alpha=0.8)
            axes[i, 0].set_title(f"Sample {i+1}: Text→Image\nToken importance for image", fontsize=11)
            axes[i, 0].set_xlabel("Token Position", fontsize=10)
            axes[i, 0].set_ylabel("Attention %", fontsize=10)
            axes[i, 0].set_xlim(-0.5, len(x) - 0.5)

            # 设置token标签
            if len(tokens) > 0:
                step = max(1, len(tokens) // 10)
                axes[i, 0].set_xticks(x[::step])
                axes[i, 0].set_xticklabels(tokens[::step], rotation=45, ha='right', fontsize=8)

            axes[i, 1].bar(x, i2t_pct[:len(x)], color="#3498db", alpha=0.8)
            axes[i, 1].set_title(f"Sample {i+1}: Image→Text\nToken importance from image", fontsize=11)
            axes[i, 1].set_xlabel("Token Position", fontsize=10)
            axes[i, 1].set_ylabel("Attention %", fontsize=10)
            axes[i, 1].set_xlim(-0.5, len(x) - 0.5)

            if len(tokens) > 0:
                step = max(1, len(tokens) // 10)
                axes[i, 1].set_xticks(x[::step])
                axes[i, 1].set_xticklabels(tokens[::step], rotation=45, ha='right', fontsize=8)

        plt.tight_layout()
        path = os.path.join(self.save_dir, "token_attention_dist.png")
        plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"✓ Token注意力分布已保存: {path}")

    def _plot_patch_attention(
        self,
        attn_t2i: torch.Tensor,
        attn_i2t: torch.Tensor,
        num_samples: int,
    ) -> None:
        """绘制图像patch级别的注意力空间分布（14x14网格）"""
        fig, axes = plt.subplots(num_samples, 2, figsize=(12, 5 * num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle("Image Patch Attention Spatial Distribution\n"
                    "Attention intensity mapped to 14×14 patch grid",
                    fontsize=14, fontweight="bold", y=1.02)

        for i in range(num_samples):
            t2i = attn_t2i[i].cpu().numpy()

            # Text → Image: 从文本到图像patch
            # t2i shape: (Lq=text_len, Lk=197) 或 (num_heads, Lq, Lk)
            if t2i.ndim == 3:
                # 对所有文本token和所有头取平均，得到每个patch的重要性
                patch_attn = t2i.mean(axis=(0, 1))  # (197,) -> 196 patches + CLS
            else:
                patch_attn = t2i.mean(axis=0)

            # 移除CLS token，取前196个
            patch_attn = patch_attn[1:] if len(patch_attn) > 196 else patch_attn
            patch_attn = patch_attn[:196]

            # reshape为14x14网格
            patch_grid = patch_attn.reshape(14, 14)

            # 归一化
            patch_grid = (patch_grid - patch_grid.min()) / (patch_grid.max() - patch_grid.min() + 1e-8)

            # 叠加到图像网格上
            sns.heatmap(
                patch_grid,
                ax=axes[i, 0],
                cmap="hot",
                cbar=True,
                cbar_kws={"label": "Normalized Attention", "shrink": 0.8},
                xticklabels=False,
                yticklabels=False,
                linewidths=0.5,
                linecolor="white",
            )
            axes[i, 0].set_title(f"Sample {i+1}: Patch Attention Heatmap\n"
                                f"Red = High attention from text",
                                fontsize=11, fontweight="bold")
            axes[i, 0].set_xlabel("Patch X (14 columns)", fontsize=10)
            axes[i, 0].set_ylabel("Patch Y (14 rows)", fontsize=10)

            # 添加颜色标注
            for row in range(14):
                for col in range(14):
                    val = patch_grid[row, col]
                    color = "white" if val > 0.5 else "black"
                    axes[i, 0].text(col + 0.5, row + 0.5, f"{val:.1f}",
                                   ha='center', va='center', fontsize=6, color=color)

            # 第二张图：多头注意力的差异（哪些头关注不同区域）
            if t2i.ndim == 3:
                # 计算不同头之间的标准差
                head_std = t2i[:, 1:, :].std(axis=0).mean(axis=1)  # (196,)
                head_std_grid = head_std.reshape(14, 14)

                sns.heatmap(
                    head_std_grid,
                    ax=axes[i, 1],
                    cmap="viridis",
                    cbar=True,
                    cbar_kws={"label": "Head Variance", "shrink": 0.8},
                    xticklabels=False,
                    yticklabels=False,
                    linewidths=0.5,
                    linecolor="white",
                )
                axes[i, 1].set_title(f"Sample {i+1}: Multi-Head Variance\n"
                                    f"Purple = heads agree, Yellow = heads disagree",
                                    fontsize=11, fontweight="bold")
                axes[i, 1].set_xlabel("Patch X (14 columns)", fontsize=10)
                axes[i, 1].set_ylabel("Patch Y (14 rows)", fontsize=10)

        plt.tight_layout()
        path = os.path.join(self.save_dir, "patch_attention_spatial.png")
        plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"✓ Patch空间注意力分布已保存: {path}")

    def _plot_multihead_analysis(
        self,
        attn_t2i: torch.Tensor,
        attn_i2t: torch.Tensor,
        input_ids: torch.Tensor,
        num_samples: int,
    ) -> None:
        """多头注意力分析 - 展示不同注意力头关注的不同模式"""
        fig, axes = plt.subplots(num_samples, 2, figsize=(16, 4 * num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle("Multi-Head Attention Analysis\n"
                    "Different attention heads capture different aspects",
                    fontsize=14, fontweight="bold", y=1.02)

        num_heads = attn_t2i.shape[1] if attn_t2i.ndim == 3 else 8

        for i in range(num_samples):
            t2i = attn_t2i[i].cpu().numpy()
            i2t = attn_i2t[i].cpu().numpy()

            tokens = self._decode_tokens(input_ids[i], 30)

            # 显示前8个头的注意力模式
            n_heads_show = min(8, num_heads)

            for h in range(n_heads_show):
                # Text → Image 每个头的注意力
                ax = axes[i, 0]
                head_t2i = t2i[h] if t2i.ndim == 3 else t2i

                # 对patch维度取平均，只看token维度
                head_t2i_mean = head_t2i.mean(axis=1)[:len(tokens)]

                ax.plot(range(len(head_t2i_mean)), head_t2i_mean,
                       alpha=0.7, label=f"Head {h+1}")

                ax.set_title(f"Sample {i+1}: T→I Head Patterns", fontsize=11)
                ax.set_xlabel("Token Position", fontsize=10)
                ax.set_ylabel("Attention to Image", fontsize=10)
                ax.set_xlim(0, len(head_t2i_mean))
                ax.grid(True, alpha=0.3)

            if len(tokens) > 0:
                axes[i, 0].legend(loc='upper right', fontsize=7, ncol=2)

            # Image → Text 头分析
            for h in range(n_heads_show):
                ax = axes[i, 1]
                head_i2t = i2t[h] if i2t.ndim == 3 else i2t

                # 对patch维度取平均，看token维度
                head_i2t_mean = head_i2t.mean(axis=0)[:len(tokens)]

                ax.plot(range(len(head_i2t_mean)), head_i2t_mean,
                       alpha=0.7, label=f"Head {h+1}")

                ax.set_title(f"Sample {i+1}: I→T Head Patterns", fontsize=11)
                ax.set_xlabel("Token Position", fontsize=10)
                ax.set_ylabel("Attention to Text", fontsize=10)
                ax.set_xlim(0, len(head_i2t_mean))
                ax.grid(True, alpha=0.3)

            if len(tokens) > 0:
                axes[i, 1].legend(loc='upper right', fontsize=7, ncol=2)

        plt.tight_layout()
        path = os.path.join(self.save_dir, "multihead_analysis.png")
        plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"✓ 多头注意力分析已保存: {path}")
