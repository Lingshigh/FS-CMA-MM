"""
ml/trainers/trainer.py
主训练器
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from datasets import Dataset
from ..config import DEFAULT_CONFIG, get_optimal_device, setup_gpu_optimization
from ..dataset import collate_fn, load_and_prepare_datasets, _global_config
from ..models import FSCMAMM, FocalLoss


class ModelTrainer:
    """
    FS-CMA-MM 端到端训练器。

    用法::

        trainer = ModelTrainer(DEFAULT_CONFIG)
        best_acc = trainer.train()

    训练完成后自动运行：
      - 注意力可视化（AttentionVisualizer）
      - t-SNE 特征可视化（FeatureVisualizer）
      - 消融实验（AblationExperiment）
      - 基线对比（BaselineComparison）
      - 少样本实验（FewShotExperiment）
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        # 优先使用 GPU，获取最优设备
        self.device = get_optimal_device()

        self.model: Optional[FSCMAMM] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler = None
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None  # 新增验证集

        # 混合精度训练
        self.use_amp = config.get("use_amp", True) and self.device.type == "cuda"
        self.scaler: Optional[GradScaler] = None  # AMP缩放器

        self.best_acc: float = 0.0
        self.best_val_acc: float = 0.0  # 基于验证集的最好成绩
        self._history: dict = {"epochs": [], "loss": [], "acc": [], "val_acc": [], "lr": []}
        self._dataset: Optional[Dataset] = None  # 用于保存实验所需的dataset引用
        self._val_dataset: Optional[Dataset] = None
        self.criterion = None  # 损失函数（FocalLoss 处理类别不平衡）

    # ── 初始化 ────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """创建输出目录，配置 GPU 优化，打印环境信息。"""
        # 配置 GPU 优化
        setup_gpu_optimization()

        os.makedirs(self.config["save_dir"], exist_ok=True)
        print("=" * 60)
        print("🚀 FS-CMA-MM 训练系统")
        print("=" * 60)
        print(f"📦 训练设备: {self.device}")
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            for i in range(gpu_count):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
                if gpu_count > 1:
                    print(f"   (当前使用 GPU {torch.cuda.current_device()})")
            print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"📁 结果目录: {self.config['save_dir']}")
        print("=" * 60)

    def load_data(self) -> Dataset:
        """加载、预处理数据集，初始化 DataLoader（支持划分验证集）。"""
        global _global_config
        _global_config = self.config

        dataset = load_and_prepare_datasets(self.config)
        self._dataset = dataset  # 保存dataset引用，用于后续实验
        dataset.set_transform(lambda x: self._preprocess_and_load(x))

        # ========== 验证集划分（新增）==========
        val_ratio = self.config.get("train_val_split", 0.1)
        if val_ratio > 0:
            dataset = dataset.train_test_split(test_size=val_ratio, seed=42)
            train_dataset = dataset["train"]
            val_dataset = dataset["test"]
            self._val_dataset = val_dataset
            val_dataset.set_transform(lambda x: self._preprocess_and_load(x))
        else:
            train_dataset = dataset
            val_dataset = None

        # ========== 优化的 DataLoader 配置 ==========
        num_workers = self.config.get("num_workers", 4)
        batch_size = self.config["batch_size"]

        # Windows平台下num_workers>0可能有兼容问题，默认为0
        import platform
        if platform.system() == "Windows":
            num_workers = 0
            print("⚠️ Windows平台，num_workers设置为0以避免多进程问题")

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=num_workers > 0,  # 保持worker进程存活
            prefetch_factor=self.config.get("prefetch_factor", 2) if num_workers > 0 else None,
        )

        if val_dataset is not None:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=self.device.type == "cuda",
                persistent_workers=num_workers > 0,
                prefetch_factor=self.config.get("prefetch_factor", 2) if num_workers > 0 else None,
            )
            print(f"\n✓ 数据划分完成: 训练 {len(train_dataset)} 条, 验证 {len(val_dataset)} 条")
        else:
            self.val_loader = None
            print(f"\n✓ 训练数据集: {len(train_dataset)} 条")

        print(f"✓ DataLoader 初始化完成，共 {len(self.train_loader)} 个 batch")
        print(f"✓ 混合精度训练(AMP): {'启用' if self.use_amp else '禁用'}")
        return dataset

    def _preprocess_and_load(self, examples: dict) -> dict:
        """预处理函数包装"""
        from ..dataset import preprocess_function
        return preprocess_function(examples, self.config)

    def build_model(self) -> None:
        """构建模型、优化器、学习率调度器（含预热）。"""
        print("\n🏗️  初始化模型...")
        self.model = FSCMAMM(
            num_classes=self.config["num_classes"],
            dim=self.config["dim"],
            use_cross_attention=True,
            config=self.config,  # 传递完整配置
        ).to(self.device)

        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  总参数量:   {total:>12,}")
        print(f"  可训练参数: {trainable:>12,}")

        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config.get("weight_decay", 0.01),
        )

        # ========== 学习率调度器（含预热）==========
        warmup_steps = self.config.get("warmup_steps", 100)
        num_training_steps = len(self.train_loader) * self.config["num_epochs"]

        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps,
        )

        # 混合精度训练的GradScaler
        if self.use_amp:
            self.scaler = GradScaler()
            print("✓ AMP (混合精度) 缩放器已初始化")

        # 损失函数：使用 FocalLoss 处理类别不平衡（Hateful Memes 约 92:8）
        self.criterion = FocalLoss(alpha=1.0, gamma=2.0)
        print("✓ FocalLoss (alpha=1.0, gamma=2.0) 已初始化（处理类别不平衡）")

        print("✓ 模型构建完成\n")

    # ── 训练循环 ──────────────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> tuple[float, float, float]:
        """
        训练单个 epoch（支持混合精度 + 梯度累积）。

        混合精度 (AMP) 原理：
        - 前向传播使用 float16，减少显存占用和计算量
        - 反向传播自动缩放梯度，避免 float16 溢出
        - 实际效果：加速 2-3 倍，显存减少约 50%

        梯度累积原理：
        - 当 GPU 显存不足以容纳大 batch 时
        - 将 batch 分多次小 batch 反向传播，累积梯度
        - 累积满指定步数后再更新参数

        Returns:
            (avg_loss, accuracy_pct, current_lr)
        """
        assert self.model is not None and self.train_loader is not None

        self.model.train()
        total_loss = correct = total = 0

        # 梯度累积配置
        grad_accum_steps = self.config.get("gradient_accumulation_steps", 1)
        use_amp = self.use_amp
        scaler = self.scaler

        from tqdm import tqdm
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1:>2}/{self.config['num_epochs']}",
        )

        for i, batch in enumerate(pbar):
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # ========== 混合精度前向传播 ==========
            if use_amp and scaler is not None:
                with autocast():
                    logits = self.model(
                        batch["pixel_values"],
                        batch["input_ids"],
                        batch["attention_mask"],
                    )
                    # 使用 FocalLoss 处理类别不平衡
                    loss = self.criterion(logits, batch["labels"])
                    # 缩放损失以实现梯度累积
                    loss = loss / grad_accum_steps

                # 反向传播（自动缩放）
                scaler.scale(loss).backward()
            else:
                # 普通模式
                logits = self.model(
                    batch["pixel_values"],
                    batch["input_ids"],
                    batch["attention_mask"],
                )
                # 使用 FocalLoss 处理类别不平衡
                loss = self.criterion(logits, batch["labels"])
                loss = loss / grad_accum_steps
                loss.backward()

            # ========== 梯度累积：满指定步数后更新参数 ==========
            # 重要：scheduler.step() 必须每个 batch 都调用（控制学习率变化）
            # 只有 optimizer.step() 和 zero_grad() 按梯度累积周期执行
            if (i + 1) % grad_accum_steps == 0:
                if use_amp and scaler is not None:
                    # 解缩放梯度（用于裁剪）
                    scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                self.optimizer.zero_grad()

            # Scheduler 每个 batch 都 step（与梯度累积分开，保证正确的 warmup/decay 曲线）
            self.scheduler.step()

            # ========== 统计（每样本计一次，不因累积而稀释）==========
            total_loss += loss.item() * grad_accum_steps  # 还原真实损失
            pred = logits.argmax(dim=1)
            correct += (pred == batch["labels"]).sum().item()
            total += batch["labels"].size(0)

            pbar.set_postfix(
                loss=f"{total_loss / (i+1):.4f}",
                acc=f"{100.0 * correct / total:.2f}%",
                lr=f"{self.scheduler.get_last_lr()[0]:.2e}",
            )

        avg_loss = total_loss / len(self.train_loader)
        acc = 100.0 * correct / total
        lr = self.scheduler.get_last_lr()[0]
        # 确保返回Python原生类型（避免Tensor序列化问题）
        if hasattr(lr, 'item'):
            lr = lr.item()
        return avg_loss, acc, lr

    def _validate(self) -> tuple[float, float]:
        """
        在验证集上评估模型。

        Returns:
            (avg_val_loss, val_accuracy_pct)
        """
        if self.val_loader is None:
            return 0.0, 0.0

        self.model.eval()
        total_loss = correct = total = 0
        all_preds: list[int] = []
        all_labels: list[int] = []

        with torch.no_grad():
            for batch in self.val_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}

                if self.use_amp:
                    with autocast():
                        logits = self.model(
                            batch["pixel_values"],
                            batch["input_ids"],
                            batch["attention_mask"],
                        )
                        loss = self.criterion(logits, batch["labels"])
                else:
                    logits = self.model(
                        batch["pixel_values"],
                        batch["input_ids"],
                        batch["attention_mask"],
                    )
                    loss = self.criterion(logits, batch["labels"])

                total_loss += loss.item()
                pred = logits.argmax(dim=1)
                correct += (pred == batch["labels"]).sum().item()
                total += batch["labels"].size(0)

                all_preds.extend(pred.cpu().numpy().tolist())
                all_labels.extend(batch["labels"].cpu().numpy().tolist())

        avg_val_loss = total_loss / len(self.val_loader)
        val_acc = 100.0 * correct / total
        return avg_val_loss, val_acc

    def _validate_full(self) -> dict:
        """
        在验证集上评估模型，返回完整指标字典。

        Returns:
            包含 loss, accuracy, precision, recall, f1, confusion_matrix 的字典
        """
        from ..metrics import compute_all_metrics

        if self.val_loader is None:
            return {
                "loss": 0.0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "confusion_matrix": [[0, 0], [0, 0]],
            }

        self.model.eval()
        total_loss = correct = total = 0
        all_preds: list[int] = []
        all_labels: list[int] = []

        with torch.no_grad():
            for batch in self.val_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}

                if self.use_amp:
                    with autocast():
                        logits = self.model(
                            batch["pixel_values"],
                            batch["input_ids"],
                            batch["attention_mask"],
                        )
                        loss = self.criterion(logits, batch["labels"])
                else:
                    logits = self.model(
                        batch["pixel_values"],
                        batch["input_ids"],
                        batch["attention_mask"],
                    )
                    loss = self.criterion(logits, batch["labels"])

                total_loss += loss.item()
                pred = logits.argmax(dim=1)
                correct += (pred == batch["labels"]).sum().item()
                total += batch["labels"].size(0)

                all_preds.extend(pred.cpu().numpy().tolist())
                all_labels.extend(batch["labels"].cpu().numpy().tolist())

        avg_val_loss = total_loss / len(self.val_loader)
        val_acc = 100.0 * correct / total

        # 计算完整指标
        metrics = compute_all_metrics(all_preds, all_labels)
        metrics["loss"] = avg_val_loss
        metrics["accuracy"] = val_acc

        return metrics

    def train(self) -> float:
        """
        完整训练流程入口（支持验证集早停）。

        Returns:
            best_acc: 训练过程中的最高验证准确率
        """
        self.setup()
        dataset = self.load_data()
        self.build_model()

        print(f"🎯 开始训练，共 {self.config['num_epochs']} 个 epoch")
        if self.val_loader is not None:
            print(f"📊 验证集比例: {self.config.get('train_val_split', 0.1)*100:.0f}%")

        # ========== 早停配置 ==========
        early_stopping_patience = self.config.get("early_stopping_patience", 5)
        patience_counter = 0
        best_model_state = None
        print(f"📈 早停耐心值: {early_stopping_patience} epochs")
        print("=" * 60)

        for epoch in range(self.config["num_epochs"]):
            # 训练
            loss, acc, lr = self._train_epoch(epoch)

            # 验证（每个epoch后）
            val_loss, val_acc = self._validate()

            # 记录历史
            self._history["epochs"].append(epoch + 1)
            self._history["loss"].append(loss)
            self._history["acc"].append(acc)
            self._history["val_acc"].append(val_acc)
            self._history["lr"].append(lr)

            # 打印摘要
            print(f"\n📊 Epoch {epoch+1} 摘要:")
            print(f"  训练 - Loss: {loss:.4f}  |  Acc: {acc:.2f}%")
            if self.val_loader is not None:
                print(f"  验证 - Loss: {val_loss:.4f}  |  Acc: {val_acc:.2f}%")
            print(f"  学习率: {lr:.2e}")

            # GPU 内存信息
            if torch.cuda.is_available():
                mem_allocated = torch.cuda.memory_allocated() / 1024**3
                mem_reserved = torch.cuda.memory_reserved() / 1024**3
                print(f"  GPU内存: 已分配 {mem_allocated:.2f} GB / 预留 {mem_reserved:.2f} GB")

            # ========== 基于验证集保存最优模型 + 早停判断 ==========
            current_val_acc = val_acc if self.val_loader else acc
            if current_val_acc > self.best_val_acc:
                self.best_val_acc = current_val_acc
                self.best_acc = acc if not self.val_loader else val_acc
                patience_counter = 0  # 重置早停计数器
                # 保存最佳模型状态用于早停后恢复
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                ckpt_path = os.path.join(self.config["save_dir"], "best_model.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "accuracy": current_val_acc,
                    "train_accuracy": acc,
                    "loss": loss,
                    "val_loss": val_loss,
                    "config": self.config,
                }, ckpt_path)
                print(f"  ✓ 新最优模型已保存 (Val-Acc: {current_val_acc:.2f}%) → {ckpt_path}")
            else:
                patience_counter += 1
                print(f"  ⚠️ 无改进 ({patience_counter}/{early_stopping_patience})")

            # ========== 早停检查 ==========
            if patience_counter >= early_stopping_patience and self.val_loader is not None:
                print(f"\n🛑 早停触发！连续 {early_stopping_patience} 个 epoch 无改进")
                # 恢复最佳模型
                if best_model_state is not None:
                    self.model.load_state_dict(best_model_state)
                    if torch.cuda.is_available():
                        self.model = self.model.cuda()
                    print(f"  ✓ 已恢复最佳模型 (Val-Acc: {self.best_val_acc:.2f}%)")
                break

            print("=" * 60)

        self._save_results(dataset)
        print(f"\n🏆 训练完成！最佳验证准确率: {self.best_val_acc:.2f}%")
        return self.best_val_acc

    def save_results(self) -> None:
        """保存最终模型、训练历史，并运行所有后续实验（公共接口）。

        此方法在 ModelTrainingService 中被调用，用于在训练完成后保存结果。
        """
        if self._dataset is None:
            print("⚠️ Dataset 未加载，无法运行后续实验")
            return
        self._save_results(self._dataset)

    # ── 结果保存 & 实验 ───────────────────────────────────────────────────────

    def _save_results(self, dataset: Dataset) -> None:
        """保存最终模型、训练历史，并运行所有后续实验。"""
        print("\n💾 保存训练结果...")

        # 最终模型权重
        final_path = os.path.join(self.config["save_dir"], "final_model.pth")
        torch.save(self.model.state_dict(), final_path)
        print(f"✓ 最终模型已保存: {final_path}")

        # 训练历史 JSON
        history = {
            **self._history,
            "best_accuracy": self.best_acc,
            "best_val_accuracy": self.best_val_acc,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        history_path = os.path.join(self.config["save_dir"], "training_history.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=4, ensure_ascii=False)
        print(f"✓ 训练历史已保存: {history_path}")

        # 后续实验（传递AMP配置）
        if self.config.get("run_visualization"):
            print("\n🎨 运行可视化实验...")
            from ..visualization import AttentionVisualizer, FeatureVisualizer
            AttentionVisualizer(self.config["save_dir"]).visualize(
                self.model, self.train_loader, self.device, num_samples=3
            )
            FeatureVisualizer(self.config["save_dir"]).visualize(
                self.model, self.train_loader, self.device, max_samples=500
            )

        if self.config.get("run_ablation"):
            from ..experiments import AblationExperiment
            AblationExperiment(self.config["save_dir"]).run(
                self.train_loader, self.device, self.config,
                use_amp=self.use_amp
            )

        if self.config.get("run_fewshot"):
            from ..experiments import FewShotExperiment
            FewShotExperiment(self.config["save_dir"]).run(
                dataset, self.device, self.config,
                use_amp=self.use_amp
            )

        if self.config.get("run_baseline_comparison"):
            from ..experiments import BaselineComparison
            print("\n📊 运行基线对比实验...")

            # 获取我们模型的完整指标
            our_metrics = self._validate_full()

            # 创建基线对比器
            bc = BaselineComparison(self.config["save_dir"])

            # 先运行基线模型训练
            bc.run_with_training(
                self.train_loader,
                self.val_loader,
                num_epochs=3,  # 基线模型训练轮数（较少）
            )

            # 更新我们模型的指标
            bc.update_our_model(our_metrics)

            # 重新生成包含所有模型指标的对比图
            bc._plot_comparison()
            bc._save_results()

        print(f"\n{'='*60}")
        print(f"🎉 全部实验完成！")
        print(f"  最佳验证准确率: {self.best_val_acc:.2f}%")
        print(f"  最佳训练准确率: {self.best_acc:.2f}%")
        print(f"  结果目录:   {self.config['save_dir']}")
        print(f"{'='*60}")


# ══════════════════════════════════════════════════════════════════════════════
# 直接运行入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🚀 FS-CMA-MM Training System")
    print("=" * 60)
    print("用法:")
    print("  直接训练:   python trainer.py")
    print("  自定义配置: from trainer import ModelTrainer, DEFAULT_CONFIG")
    print("              config = {**DEFAULT_CONFIG, 'num_epochs': 10}")
    print("              ModelTrainer(config).train()")
    print("=" * 60)

    trainer = ModelTrainer(DEFAULT_CONFIG)
    best_acc = trainer.train()
    print(f"\n✅ 训练完成！最佳准确率: {best_acc:.2f}%")
