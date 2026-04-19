"""
ml/experiments/fewshot.py
少样本学习实验
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import Dataset
from ..config import get_optimal_device
from ..dataset import _preprocess_wrapper, collate_fn
from ..models import FSCMAMM


class FewShotExperiment:
    """
    少样本学习实验：在不同训练集规模下评估模型性能，
    绘制准确率/损失随样本量变化的学习曲线。

    优化点：样本越少，epoch越多，避免欠拟合
    """

    SAMPLE_SIZES: list[int] = [100, 500, 1000, 2000, 5000]

    # 样本量对应的epoch数（样本越少，epoch越多）
    EPOCHS_MAP: dict[int, int] = {
        100: 15,   # 极少量数据需要更多epoch充分学习
        500: 10,
        1000: 5,
        2000: 3,
        5000: 2,
    }

    def __init__(self, save_dir: str) -> None:
        self.save_dir = os.path.join(save_dir, "few_shot_learning")
        os.makedirs(self.save_dir, exist_ok=True)
        self.results: dict[int, dict] = {}

    def _get_epochs_for_samples(self, n_samples: int) -> int:
        """根据样本量返回合适的epoch数"""
        for threshold, epochs in sorted(self.EPOCHS_MAP.items(), reverse=True):
            if n_samples <= threshold:
                return epochs
        return 2

    def run(
        self,
        full_dataset: Dataset,
        device: torch.device,
        config: dict,
        use_amp: bool = False,
    ) -> None:
        global _global_config
        from ..dataset import _global_config
        _global_config = config           # 供多进程 worker 使用

        print("\n" + "=" * 60)
        print("🎯 少样本学习实验")
        print("=" * 60)

        for n in self.SAMPLE_SIZES:
            actual_n = min(n, len(full_dataset))
            num_epochs = self._get_epochs_for_samples(actual_n)
            print(f"\n▶ 训练样本数: {actual_n} (epochs: {num_epochs})")

            subset = full_dataset.select(range(actual_n))
            subset.set_transform(_preprocess_wrapper)
            loader = DataLoader(
                subset,
                batch_size=config["batch_size"],
                shuffle=True,
                collate_fn=collate_fn,
                num_workers=0,           # Windows 兼容
            )

            model = FSCMAMM(
                num_classes=config["num_classes"],
                dim=config["dim"],
                config=config,  # 传递配置以支持轻量模型
            ).to(device)
            optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])

            # 混合精度支持
            scaler = GradScaler() if use_amp else None

            correct = total = total_loss = 0

            for epoch in range(num_epochs):
                model.train()
                for batch in tqdm(loader, desc=f"  Epoch {epoch+1}/{num_epochs}"):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    optimizer.zero_grad()

                    if use_amp and scaler:
                        with autocast():
                            logits = model(
                                batch["pixel_values"],
                                batch["input_ids"],
                                batch["attention_mask"],
                            )
                            loss = F.cross_entropy(logits, batch["labels"])
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        logits = model(
                            batch["pixel_values"],
                            batch["input_ids"],
                            batch["attention_mask"],
                        )
                        loss = F.cross_entropy(logits, batch["labels"])
                        loss.backward()
                        optimizer.step()

                    total_loss += loss.item()
                    pred = logits.argmax(dim=1)
                    correct += (pred == batch["labels"]).sum().item()
                    total += batch["labels"].size(0)

            acc = 100.0 * correct / total
            loss = total_loss / len(loader)
            self.results[n] = {"accuracy": acc, "loss": loss}
            print(f"  ✓ n={actual_n}: Acc={acc:.2f}%  Loss={loss:.4f}")

        self._plot()
        self._save()

    def _plot(self) -> None:
        sizes = sorted(self.results.keys())
        accs = [self.results[n]["accuracy"] for n in sizes]
        losses = [self.results[n]["loss"] for n in sizes]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle("Few-Shot Learning Performance", fontsize=14, fontweight="bold")

        ax1.plot(sizes, accs, "o-", linewidth=2, markersize=8, color="#2ecc71", label="FS-CMA-MM")
        ax1.set_xlabel("Training Samples", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold")
        ax1.set_title("Accuracy vs Sample Size")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        for x, y in zip(sizes, accs):
            ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                         xytext=(0, 10), ha="center", fontweight="bold")

        ax2.plot(sizes, losses, "s-", linewidth=2, markersize=8, color="#e74c3c", label="FS-CMA-MM")
        ax2.set_xlabel("Training Samples", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Loss", fontsize=12, fontweight="bold")
        ax2.set_title("Loss vs Sample Size")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        for x, y in zip(sizes, losses):
            ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                         xytext=(0, -15), ha="center", fontweight="bold")

        plt.tight_layout()
        path = os.path.join(self.save_dir, "few_shot_curve.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"✓ 少样本学习曲线已保存: {path}")

    def _save(self) -> None:
        # JSON key 必须为字符串
        data = {str(k): v for k, v in self.results.items()}
        path = os.path.join(self.save_dir, "few_shot_results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f"✓ 少样本结果 JSON 已保存: {path}")
