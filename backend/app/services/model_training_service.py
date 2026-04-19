"""
模型训练服务 - FS-CMA-MM 真实模型训练
复用 model_core.py 中的 ModelTrainer 实现
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

# 延迟导入 torch，避免模块加载时 DLL 初始化失败导致整个服务崩溃
# 如果 torch 导入失败，将在 _try_load_model_core() 中捕获并提供友好的错误提示
torch = None

# ml 目录路径 - 用于导入 model_core
# 文件位置: 毕设/backend/app/services/model_training_service.py
# ml 位置: 毕设/backend/ml/
# 注意：ml 目录现在是一个包（有 __init__.py），使用绝对导入
BACKEND_DIR = Path(__file__).resolve().parent.parent
ML_DIR = BACKEND_DIR / "ml"

# 将 backend 目录添加到 sys.path（以便从 app 包进行相对导入）
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# 懒加载标志
_model_core_loaded = False
_model_core_import_error = None
DEFAULT_CONFIG = {
    # ========== 训练效率优化 ==========
    'batch_size': 32,                      # 增大4倍以提高GPU利用率
    'gradient_accumulation_steps': 4,        # 梯度累积，有效batch=128
    'use_amp': True,                       # 启用混合精度训练(AMP)，加速2-3倍
    'num_workers': 4,                      # 数据加载并行进程数
    'prefetch_factor': 2,                   # 每个worker预取的batch数

    # ========== 训练参数 ==========
    'num_epochs': 15,                      # 优化：从 5 提升到 15，提升模型收敛性
    'learning_rate': 3e-4,                  # 增大lr配合大batch训练
    'weight_decay': 0.01,                  # 权重衰减
    'warmup_steps': 100,                    # 学习率预热步数
    'early_stopping_patience': 5,          # 早停耐心值，防止过拟合

    # ========== 模型结构 ==========
    'num_classes': 2,
    'dim': 768,
    'use_lightweight_model': False,         # 可选：使用轻量模型

    # ========== 数据集配置 ==========
    'save_dir': r'D:\FS_CMA_MM_Results',
    'use_hateful_memes': True,
    'use_flickr30k': True,
    'use_coco': True,
    'max_samples_per_dataset': 5000,
    'hateful_memes_img_dir': r'D:\hateful_memes\img',
    'train_val_split': 0.1,                 # 验证集比例

    # ========== 实验开关 ==========
    'run_ablation': False,                   # 默认关闭，加快主训练速度
    'run_visualization': False,
    'run_baseline_comparison': False,
    'run_fewshot': False,                   # 少样本实验（独立运行）
}


def _try_load_model_core():
    """尝试懒加载 model_core 模块和 torch"""
    global _model_core_loaded, _model_core_import_error, torch

    # 先尝试导入 torch
    if torch is None:
        try:
            import torch as _torch
            torch = _torch
            print(f"[ML] torch imported successfully, version: {torch.__version__}")
        except OSError as e:
            torch_load_error = str(e)
            print(f"[ML] torch DLL load failed: {torch_load_error}")
            print(f"[ML] HINT: This usually means Visual C++ Redistributable is missing or corrupted.")
            print(f"[ML] HINT: Try: 1) Install Visual C++ Redistributable 2019/2022")
            print(f"[ML] HINT: 2) Reinstall PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu")
            _model_core_import_error = f"torch DLL load failed: {torch_load_error}"
            return False
        except Exception as e:
            _model_core_import_error = str(e)
            print(f"[ML] Failed to import torch: {e}")
            return False

    if _model_core_loaded:
        return True

    try:
        # 设置 HuggingFace 缓存路径
        os.environ['HF_HOME'] = os.environ.get('HF_HOME', r'D:\hf_cache')
        os.environ['TORCH_HOME'] = os.environ.get('TORCH_HOME', r'D:\torch_cache')
        os.environ['HF_DATASETS_CACHE'] = os.environ.get('HF_DATASETS_CACHE', r'D:\datasets_cache')
        os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

        # 导入 ml 包（新的模块化结构）
        from ml import ModelTrainer, FSCMAMM
        from ml.dataset import load_and_prepare_datasets, preprocess_function, collate_fn

        # 将导入的类放到全局作用域
        globals()['ModelTrainer'] = ModelTrainer
        globals()['FSCMAMM'] = FSCMAMM
        globals()['load_and_prepare_datasets'] = load_and_prepare_datasets
        globals()['preprocess_function'] = preprocess_function
        globals()['collate_fn'] = collate_fn

        _model_core_loaded = True
        _model_core_import_error = None
        print("[ML] model_core loaded successfully")
        return True

    except Exception as e:
        _model_core_import_error = str(e)
        print(f"[ML] Failed to load model_core: {e}")
        return False


class TrainingProgress:
    """训练进度追踪器"""

    def __init__(self):
        self.status = "idle"  # idle, preparing, running, completed, failed, stopped
        self.progress = 0
        self.current_epoch = 0
        self.total_epochs = 0
        self.current_loss = 0.0
        self.current_acc = 0.0
        self.best_acc = 0.0
        self.best_epoch = 0
        self.logs: List[str] = []
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.error_message: Optional[str] = None
        self.model_path: Optional[str] = None
        self.learning_rate = 0.0

    def to_dict(self) -> Dict[str, Any]:
        # 安全地将值转换为Python原生类型（处理Tensor等）
        def safe_round(val, digits):
            if hasattr(val, 'item'):  # Tensor
                val = val.item()
            try:
                return round(float(val), digits)
            except (TypeError, ValueError):
                return val

        return {
            "status": self.status,
            "progress": self.progress,
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "current_loss": safe_round(self.current_loss, 4),
            "current_acc": safe_round(self.current_acc, 2),
            "best_acc": safe_round(self.best_acc, 2),
            "best_epoch": self.best_epoch,
            "logs": self.logs[-100:],  # 只返回最后100条日志
            "error_message": self.error_message,
            "model_path": self.model_path,
            "learning_rate": safe_round(self.learning_rate, 6),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class ModelTrainingService:
    """
    FS-CMA-MM 模型训练服务
    支持真实的ViT-BERT双编码器训练
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._training_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._progress = TrainingProgress()
        self._current_session_id: Optional[int] = None
        self._save_dir = r"D:\FS_CMA_MM_Results"

    def get_progress(self) -> TrainingProgress:
        """获取当前训练进度"""
        return self._progress

    def log(self, message: str, level: str = "info"):
        """记录日志"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] [{level.upper()}] {message}"
        self._progress.logs.append(log_entry)
        print(log_entry)

    def update_progress(
        self,
        status: str = None,
        progress: int = None,
        current_epoch: int = None,
        total_epochs: int = None,
        current_loss: float = None,
        current_acc: float = None,
        best_acc: float = None,
        best_epoch: int = None,
        learning_rate: float = None,
        error_message: str = None,
        model_path: str = None,
        started_at: datetime = None,
        completed_at: datetime = None,
    ):
        """更新训练进度"""
        if status is not None:
            self._progress.status = status
        if progress is not None:
            self._progress.progress = progress
        if current_epoch is not None:
            self._progress.current_epoch = current_epoch
        if total_epochs is not None:
            self._progress.total_epochs = total_epochs
        if current_loss is not None:
            self._progress.current_loss = current_loss
        if current_acc is not None:
            self._progress.current_acc = current_acc
        if best_acc is not None:
            self._progress.best_acc = best_acc
        if best_epoch is not None:
            self._progress.best_epoch = best_epoch
        if learning_rate is not None:
            self._progress.learning_rate = learning_rate
        if error_message is not None:
            self._progress.error_message = error_message
        if model_path is not None:
            self._progress.model_path = model_path
        if started_at is not None:
            self._progress.started_at = started_at
        if completed_at is not None:
            self._progress.completed_at = completed_at

        # 持久化进度到文件，确保前端轮询能获取最新状态
        self._persist_progress()

    def _persist_progress(self):
        """将进度持久化到文件，防止内存状态在多线程环境下不一致"""
        try:
            progress_file = os.path.join(self._save_dir, "training_progress.json")
            os.makedirs(self._save_dir, exist_ok=True)

            # 使用时间戳确保文件写入的原子性
            temp_file = progress_file + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self._progress.to_dict(), f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())  # 强制刷新到磁盘

            # 原子性重命名
            if os.path.exists(progress_file):
                os.remove(progress_file)
            os.rename(temp_file, progress_file)
        except Exception as e:
            print(f"[进度持久化失败] {e}")

    def start_training(
        self,
        session_id: int,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        启动模型训练

        Args:
            session_id: 训练会话ID
            config: 训练配置

        Returns:
            启动结果
        """
        if self._progress.status == "running":
            return {
                "success": False,
                "message": "训练已在运行中",
                "session_id": self._current_session_id,
            }

        if self._training_thread and self._training_thread.is_alive():
            return {
                "success": False,
                "message": "有训练任务正在进行",
                "session_id": self._current_session_id,
            }

        # 懒加载模型核心
        if not _try_load_model_core():
            return {
                "success": False,
                "message": f"模型加载失败: {_model_core_import_error}。"
                         "可能原因: 1) 网络无法访问HuggingFace; 2) 依赖库未安装; "
                         "3) 模型文件损坏。请检查网络后重试。",
                "session_id": session_id,
            }

        # 合并配置
        training_config = DEFAULT_CONFIG.copy()
        if config:
            training_config.update(config)

        # 确保保存目录存在
        os.makedirs(training_config.get('save_dir', self._save_dir), exist_ok=True)

        self._current_session_id = session_id
        self._stop_event.clear()

        # 重置进度
        self._progress = TrainingProgress()
        self.update_progress(
            status="preparing",
            progress=0,
            total_epochs=training_config.get('num_epochs', 5),
            started_at=datetime.now(),
        )

        # 启动训练线程
        self._training_thread = threading.Thread(
            target=self._run_training,
            args=(training_config, session_id),
            daemon=True,
        )
        self._training_thread.start()

        return {
            "success": True,
            "message": "训练已启动",
            "session_id": session_id,
            "config": training_config,
        }

    def _run_training(self, config: Dict[str, Any], session_id: int):
        """在独立线程中运行训练"""
        global torch

        # 确保 torch 已加载
        if torch is None:
            try:
                import torch as _torch
                torch = _torch
            except Exception as e:
                error_msg = f"无法加载 torch: {str(e)}"
                self.log(error_msg, "error")
                self.update_progress(
                    status="failed",
                    error_message=error_msg,
                    completed_at=datetime.now(),
                )
                return

        try:
            self.log("=" * 60)
            self.log(f"🚀 FS-CMA-MM 训练任务 #{session_id}")
            self.log("=" * 60)
            if torch.cuda.is_available():
                self.log(f"✅ GPU加速已启用")
                self.log(f"   GPU: {torch.cuda.get_device_name(0)}")
                self.log(f"   CUDA: {torch.version.cuda}")
                if config.get('use_amp', True):
                    self.log(f"   AMP混合精度: 启用 (加速2-3倍)")
            else:
                self.log(f"⚠️ 使用CPU训练（建议配置GPU以加速）")
            self.log(f"📦 配置: batch_size={config['batch_size']}, epochs={config['num_epochs']}")
            if config.get('gradient_accumulation_steps', 1) > 1:
                effective_batch = config['batch_size'] * config['gradient_accumulation_steps']
                self.log(f"   有效batch: {effective_batch} (累积{config['gradient_accumulation_steps']}步)")
            self.log("=" * 60)

            self.update_progress(status="running", progress=5)

            # 获取 ModelTrainer
            ModelTrainer = globals().get('ModelTrainer')
            if ModelTrainer is None:
                raise RuntimeError("模型核心模块不可用，请确保 model_core.py 存在且可正常导入")

            # 创建训练器
            trainer = ModelTrainer(config)

            # 训练循环
            self.update_progress(status="running", progress=10)

            # 运行训练
            self._run_training_sync(trainer, config)

        except Exception as e:
            error_msg = f"训练出错: {str(e)}\n{traceback.format_exc()}"
            self.log(error_msg, "error")
            self.update_progress(
                status="failed",
                error_message=str(e),
                completed_at=datetime.now(),
            )

    def _run_training_sync(self, trainer, config: Dict[str, Any]):
        """同步运行训练（实际训练逻辑）"""
        try:
            # Setup
            self.log("📦 初始化训练环境...")
            trainer.setup()
            self.update_progress(progress=15)

            # Load data
            self.log("📊 加载数据集...")
            train_dataset = trainer.load_data()
            self.update_progress(progress=30)

            # Build model
            self.log("🏗️ 构建模型...")
            trainer.build_model()
            self.update_progress(progress=40)

            # Train
            self.log(f"🎯 开始训练 ({config['num_epochs']} epochs)...")
            self.update_progress(progress=50)

            trainer.best_acc = 0

            for epoch in range(config['num_epochs']):
                if self._stop_event.is_set():
                    self.log("⚠️ 训练被用户停止")
                    self.update_progress(status="stopped")
                    return

                # 训练一个epoch
                avg_loss, acc, lr = trainer._train_epoch(epoch)

                # 更新进度
                progress = 50 + int(40 * (epoch + 1) / config['num_epochs'])
                self.update_progress(
                    progress=progress,
                    current_epoch=epoch + 1,
                    current_loss=avg_loss,
                    current_acc=acc,
                    best_acc=max(acc, trainer.best_acc),
                    learning_rate=lr,
                )

                self.log(f"Epoch {epoch + 1}/{config['num_epochs']} - Loss: {avg_loss:.4f}, Acc: {acc:.2f}%, LR: {lr:.6f}")

                # 保存最佳模型
                if acc > trainer.best_acc:
                    trainer.best_acc = acc
                    torch.save(
                        {
                            'epoch': epoch,
                            'model_state_dict': trainer.model.state_dict(),
                            'optimizer_state_dict': trainer.optimizer.state_dict(),
                            'accuracy': acc,
                            'loss': avg_loss,
                        },
                        os.path.join(config['save_dir'], 'best_model.pth')
                    )
                    self.log(f"  ✓ 新最佳模型! Acc: {acc:.2f}%")
                    self.update_progress(best_epoch=epoch + 1)

                trainer.scheduler.step()

            # 保存结果（包括实验，可视化等）
            self.update_progress(progress=90)
            trainer.save_results()

            # 完成
            self.update_progress(
                status="completed",
                progress=100,
                completed_at=datetime.now(),
                model_path=os.path.join(config['save_dir'], 'best_model.pth'),
            )
            self.log("=" * 60)
            self.log(f"🎉 训练完成! 最佳准确率: {trainer.best_acc:.2f}%")
            self.log(f"📁 结果保存至: {config['save_dir']}")
            self.log("=" * 60)

        except Exception as e:
            raise e

    def stop_training(self) -> Dict[str, Any]:
        """停止训练"""
        if self._progress.status != "running":
            return {
                "success": False,
                "message": "没有正在运行的训练",
            }

        self.log("🛑 正在停止训练...")
        self._stop_event.set()

        # 等待线程结束
        if self._training_thread and self._training_thread.is_alive():
            self._training_thread.join(timeout=5)

        self.update_progress(
            status="stopped",
            completed_at=datetime.now(),
            error_message="用户手动停止",
        )

        return {
            "success": True,
            "message": "训练已停止",
            "session_id": self._current_session_id,
        }

    def get_status(self) -> Dict[str, Any]:
        """获取当前训练状态，优先从文件读取以确保多线程环境下的一致性"""
        progress_file = os.path.join(self._save_dir, "training_progress.json")
        try:
            if os.path.exists(progress_file):
                with open(progress_file, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            print(f"[读取进度文件失败] {e}")
        return self._progress.to_dict()

    def get_default_config(self) -> Dict[str, Any]:
        """获取默认训练配置"""
        return DEFAULT_CONFIG.copy()

    def validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """验证训练配置"""
        errors = []
        warnings = []

        # 检查必要参数
        if config.get('batch_size', 8) < 1:
            errors.append("Batch size 必须大于 0")
        if config.get('num_epochs', 5) < 1:
            errors.append("Epochs 必须大于 0")
        if config.get('learning_rate', 5e-5) <= 0:
            errors.append("Learning rate 必须大于 0")

        # 检查数据集选择
        if not any([
            config.get('use_hateful_memes', True),
            config.get('use_flickr30k', True),
            config.get('use_coco', True),
        ]):
            errors.append("至少需要选择一个数据集")

        # 警告
        if config.get('batch_size', 8) > 32:
            warnings.append("较大的 batch size 可能导致 GPU 内存不足")

        if config.get('max_samples_per_dataset', 5000) > 10000:
            warnings.append("较大的样本数可能增加训练时间")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    def get_datasets_info(self) -> Dict[str, Any]:
        """获取数据集信息"""
        return {
            "datasets": [
                {
                    "id": "hateful_memes",
                    "name": "Hateful Memes",
                    "description": "Facebook AI 仇恨言论图像数据集",
                    "url": "https://facebookresearch.github.io/hatefulmemeschallenge/",
                    "size": "10,000+ 图像",
                    "requires_local_images": True,
                    "image_dir_key": "hateful_memes_img_dir",
                },
                {
                    "id": "flickr30k",
                    "name": "Flickr30k",
                    "description": "图像描述匹配数据集",
                    "url": "https://web.engr.illinois.edu/~bhoiu/Flickr30k_entities/",
                    "size": "31,000 图像, 每图5描述",
                    "requires_local_images": False,
                },
                {
                    "id": "hate_speech_curated",
                    "name": "Hate Speech Detection",
                    "description": "仇恨言论检测数据集（纯文本）",
                    "url": "D:\\hf_cache\\Hate Speech Detection curated Dataset",
                    "size": "约440,000条文本",
                    "requires_local_images": False,
                },
            ],
            "default_config": DEFAULT_CONFIG.copy(),
        }


# 全局单例实例
model_training_service = ModelTrainingService()
