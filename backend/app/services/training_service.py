"""
训练服务：处理模型训练相关逻辑
"""
from __future__ import annotations

import json
import asyncio
import tempfile
import math
import random
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path

from app.config import settings
from app.models.training_data import TrainingData, TrainingSession
from app.database import AsyncSessionLocal
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update


class TrainingService:
    """
    训练服务，负责协调模型训练任务
    """

    def __init__(self):
        self._training_tasks: Dict[int, asyncio.Task] = {}

    async def prepare_training_data(
        self,
        db: AsyncSession,
        session_id: int,
        data_filter: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        准备训练数据，将数据库中的数据导出为临时文件

        Args:
            db: 数据库会话
            session_id: 训练会话ID
            data_filter: 数据筛选条件

        Returns:
            数据文件路径
        """
        # 查询训练数据
        query = select(TrainingData).where(TrainingData.is_active == True)

        if data_filter:
            # 简单的筛选条件处理
            if "label" in data_filter:
                query = query.where(TrainingData.label == data_filter["label"])
            if "is_verified" in data_filter:
                query = query.where(TrainingData.is_verified == data_filter["is_verified"])
            if "source" in data_filter:
                query = query.where(TrainingData.source == data_filter["source"])

        result = await db.execute(query)
        training_items = result.scalars().all()

        if not training_items:
            raise ValueError("没有可用的训练数据")

        # 创建临时目录
        temp_dir = Path(tempfile.gettempdir()) / "fscmamm_training" / f"session_{session_id}"
        temp_dir.mkdir(parents=True, exist_ok=True)

        # 准备数据文件（JSON格式）
        data_file = temp_dir / "training_data.json"
        data_list = []

        for item in training_items:
            data_entry = {
                "text": item.text,
                "label": 1 if item.label == "hateful" else 0,
                "dataset_source": item.source,
            }

            # 如果有图片数据
            if item.image_data:
                # 保存图片文件
                img_dir = temp_dir / "images"
                img_dir.mkdir(exist_ok=True)
                img_filename = f"{item.id}.jpg"

                # 这里需要处理base64图片数据
                # 暂时跳过图片处理，仅支持文本数据
                pass

            data_list.append(data_entry)

        # 保存数据文件
        with open(data_file, 'w', encoding='utf-8') as f:
            json.dump(data_list, f, ensure_ascii=False, indent=2)

        # 保存数据集信息
        info_file = temp_dir / "dataset_info.json"
        info = {
            "total_samples": len(data_list),
            "hateful_count": sum(1 for item in data_list if item["label"] == 1),
            "normal_count": sum(1 for item in data_list if item["label"] == 0),
            "created_at": datetime.now().isoformat(),
            "session_id": session_id,
        }
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

        return str(temp_dir)

    async def start_training(
        self,
        session_id: int,
        config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        启动模型训练（异步任务）

        Args:
            session_id: 训练会话ID
            db: 数据库会话
            config: 训练配置

        Returns:
            训练任务信息
        """
        if session_id in self._training_tasks:
            raise ValueError(f"训练会话 {session_id} 已在运行中")

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(TrainingSession).where(TrainingSession.id == session_id)
            )
            session = result.scalar_one_or_none()

            if not session:
                raise ValueError(f"训练会话 {session_id} 不存在")

            if session.status == "running":
                raise ValueError(f"训练会话 {session_id} 已在运行中")

            # 准备训练数据
            try:
                data_dir = await self.prepare_training_data(db, session_id)
            except Exception as e:
                session.status = "failed"
                session.error_message = f"数据准备失败: {str(e)}"
                await db.commit()
                raise

        # 创建训练任务
        task = asyncio.create_task(self._run_training_task(session_id, data_dir))
        self._training_tasks[session_id] = task

        return {
            "session_id": session_id,
            "status": "started",
            "task_id": id(task),
            "data_dir": data_dir,
        }

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text = (text or "").lower()
        clean = []
        for ch in text:
            if ch.isalnum() or "\u4e00" <= ch <= "\u9fff":
                clean.append(ch)
            else:
                clean.append(" ")
        tokens = [w for w in "".join(clean).split() if w]
        return tokens[:256]

    @staticmethod
    def _predict_nb(
        tokens: List[str],
        hateful_counts: Dict[str, int],
        non_counts: Dict[str, int],
        hateful_total: int,
        non_total: int,
        vocab_size: int,
        prior_h: float,
        prior_n: float,
    ) -> Tuple[float, float]:
        # Laplace smoothing
        log_h = math.log(max(prior_h, 1e-8))
        log_n = math.log(max(prior_n, 1e-8))

        for tok in tokens:
            h_cnt = hateful_counts.get(tok, 0) + 1
            n_cnt = non_counts.get(tok, 0) + 1
            log_h += math.log(h_cnt / (hateful_total + vocab_size))
            log_n += math.log(n_cnt / (non_total + vocab_size))

        m = max(log_h, log_n)
        p_h = math.exp(log_h - m)
        p_n = math.exp(log_n - m)
        s = p_h + p_n
        return p_h / s, p_n / s

    async def _run_training_task(self, session_id: int, data_dir: str):
        """
        运行训练任务（后台异步）
        """
        try:
            async with AsyncSessionLocal() as db:
                result = await db.execute(
                    select(TrainingSession).where(TrainingSession.id == session_id)
                )
                session = result.scalar_one_or_none()
                if not session:
                    return

                # 标记开始
                session.status = "running"
                session.started_at = datetime.utcnow()
                session.progress_percentage = 5
                session.current_epoch = 0
                session.error_message = None
                await db.commit()

                dataset_path = Path(data_dir) / "training_data.json"
                if not dataset_path.exists():
                    raise RuntimeError("训练数据文件不存在")

                raw = json.loads(dataset_path.read_text(encoding="utf-8"))
                if len(raw) < 2:
                    raise RuntimeError("训练数据至少需要2条")

                all_items = []
                for row in raw:
                    tokens = self._tokenize(row.get("text", ""))
                    label = int(row.get("label", 0))
                    if tokens:
                        all_items.append((tokens, label))

                if len(all_items) < 2:
                    raise RuntimeError("有效训练数据不足")

                random.shuffle(all_items)
                split_idx = max(1, int(len(all_items) * 0.8))
                train_items = all_items[:split_idx]
                val_items = all_items[split_idx:] if split_idx < len(all_items) else all_items[-1:]

                session.progress_percentage = 10
                await db.commit()

                hateful_counts: Dict[str, int] = {}
                non_counts: Dict[str, int] = {}
                hateful_total = 0
                non_total = 0
                hateful_docs = 0
                non_docs = 0

                best_acc = -1.0
                best_epoch = 0
                best_snapshot = None

                epochs = max(1, int(session.num_epochs))
                for epoch in range(1, epochs + 1):
                    # 每个epoch都用训练集更新一次参数（真实训练迭代）
                    for tokens, label in train_items:
                        if label == 1:
                            hateful_docs += 1
                            for tok in tokens:
                                hateful_counts[tok] = hateful_counts.get(tok, 0) + 1
                                hateful_total += 1
                        else:
                            non_docs += 1
                            for tok in tokens:
                                non_counts[tok] = non_counts.get(tok, 0) + 1
                                non_total += 1

                    vocab_size = max(2, len(set(hateful_counts) | set(non_counts)))
                    prior_h = hateful_docs / max(hateful_docs + non_docs, 1)
                    prior_n = non_docs / max(hateful_docs + non_docs, 1)

                    # 验证集评估
                    correct = 0
                    losses = []
                    for tokens, label in val_items:
                        ph, pn = self._predict_nb(
                            tokens,
                            hateful_counts,
                            non_counts,
                            hateful_total,
                            non_total,
                            vocab_size,
                            prior_h,
                            prior_n,
                        )
                        pred = 1 if ph >= pn else 0
                        if pred == label:
                            correct += 1
                        p_true = ph if label == 1 else pn
                        losses.append(-math.log(max(p_true, 1e-8)))

                    acc = correct / max(len(val_items), 1)
                    loss = sum(losses) / max(len(losses), 1)

                    if acc >= best_acc:
                        best_acc = acc
                        best_epoch = epoch
                        best_snapshot = {
                            "hateful_counts": hateful_counts,
                            "non_counts": non_counts,
                            "hateful_total": hateful_total,
                            "non_total": non_total,
                            "hateful_docs": hateful_docs,
                            "non_docs": non_docs,
                            "vocab_size": vocab_size,
                        }

                    session.current_epoch = epoch
                    session.progress_percentage = 10 + int(85 * epoch / epochs)
                    session.accuracy = int(acc * 10000)  # 例如 0.8734 -> 8734
                    session.loss = int(loss * 1000)
                    session.best_epoch = best_epoch
                    await db.commit()

                    await asyncio.sleep(0.2)

                # 保存模型快照
                save_dir = Path(settings.DATA_DIR) / "training_results" / f"session_{session_id}"
                save_dir.mkdir(parents=True, exist_ok=True)
                model_path = save_dir / "best_model_nb.json"
                metrics_path = save_dir / "metrics.json"

                model_payload = {
                    "model_type": "naive_bayes_text",
                    "trained_at": datetime.utcnow().isoformat(),
                    "best_epoch": best_epoch,
                    "best_accuracy": round(best_acc, 4),
                    "snapshot": best_snapshot or {},
                }
                model_path.write_text(json.dumps(model_payload, ensure_ascii=False, indent=2), encoding="utf-8")

                metrics_payload = {
                    "num_epochs": epochs,
                    "best_epoch": best_epoch,
                    "best_accuracy": round(best_acc, 4),
                }
                metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

                # 更新训练样本使用次数
                await db.execute(
                    update(TrainingData)
                    .where(TrainingData.is_active == True)
                    .values(times_used=TrainingData.times_used + 1)
                )

                session.status = "completed"
                session.progress_percentage = 100
                session.completed_at = datetime.utcnow()
                session.model_path = str(model_path)
                session.error_message = None
                await db.commit()

        except Exception as e:
            async with AsyncSessionLocal() as db:
                result = await db.execute(
                    select(TrainingSession).where(TrainingSession.id == session_id)
                )
                session = result.scalar_one_or_none()
                if session:
                    session.status = "failed"
                    session.error_message = str(e)
                    session.completed_at = datetime.utcnow()
                    await db.commit()
        finally:
            self._training_tasks.pop(session_id, None)

    async def stop_training(self, session_id: int) -> bool:
        """
        停止训练任务
        """
        task = self._training_tasks.get(session_id)
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            self._training_tasks.pop(session_id, None)
            return True
        return False

    async def get_training_status(self, session_id: int, db: AsyncSession) -> Dict[str, Any]:
        """
        获取训练状态
        """
        from app.models.training_data import TrainingSession
        result = await db.execute(
            select(TrainingSession).where(TrainingSession.id == session_id)
        )
        session = result.scalar_one_or_none()

        if not session:
            raise ValueError(f"训练会话 {session_id} 不存在")

        return {
            "session_id": session_id,
            "status": session.status,
            "progress": session.progress_percentage,
            "current_epoch": session.current_epoch,
            "total_epochs": session.num_epochs,
            "accuracy": session.accuracy / 10000 if session.accuracy is not None else None,
            "loss": session.loss / 1000 if session.loss else None,
            "message": session.error_message,
            "started_at": session.started_at.isoformat() if session.started_at else None,
            "completed_at": session.completed_at.isoformat() if session.completed_at else None,
        }


# 全局训练服务实例
training_service = TrainingService()