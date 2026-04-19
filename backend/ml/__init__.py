"""
ml package - 机器学习模型核心模块

模块结构:
  - config: 配置常量、GPU优化设置
  - dataset: 数据集加载、预处理、图像工具
  - models: 模型定义 (FSCMAMM, CrossModalAttention, FocalLoss)
  - trainers: 主训练器 (ModelTrainer)
  - visualization: 可视化工具 (AttentionVisualizer, FeatureVisualizer)
  - experiments: 实验工具 (AblationExperiment, BaselineComparison, FewShotExperiment)
  - metrics: 评估指标工具
"""
from .config import (
    DEFAULT_CONFIG,
    setup_gpu_optimization,
    get_optimal_device,
    clear_gpu_memory,
)
from .models import (
    FSCMAMM,
    CrossModalAttention,
    FocalLoss,
    label_smoothed_cross_entropy,
)
from .metrics import (
    compute_precision_recall_f1,
    compute_confusion_matrix,
    compute_confidence_interval,
    compute_all_metrics,
    plot_confusion_matrix,
    aggregate_multi_seed_results,
)
from .trainers import ModelTrainer
from .dataset import (
    load_and_prepare_datasets,
    preprocess_function,
    collate_fn,
)
from .visualization import (
    AttentionVisualizer,
    FeatureVisualizer,
)
from .experiments import (
    AblationExperiment,
    BaselineComparison,
    FewShotExperiment,
)

__all__ = [
    # config
    "DEFAULT_CONFIG",
    "setup_gpu_optimization",
    "get_optimal_device",
    "clear_gpu_memory",
    # models
    "FSCMAMM",
    "CrossModalAttention",
    "FocalLoss",
    "label_smoothed_cross_entropy",
    # metrics
    "compute_precision_recall_f1",
    "compute_confusion_matrix",
    "compute_confidence_interval",
    "compute_all_metrics",
    "plot_confusion_matrix",
    "aggregate_multi_seed_results",
    # trainers
    "ModelTrainer",
    # dataset
    "load_and_prepare_datasets",
    "preprocess_function",
    "collate_fn",
    # visualization
    "AttentionVisualizer",
    "FeatureVisualizer",
    # experiments
    "AblationExperiment",
    "BaselineComparison",
    "FewShotExperiment",
]
