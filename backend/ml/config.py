"""
ml/config.py
配置常量、GPU优化设置
"""
from __future__ import annotations

import os
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
_DEFAULT_SAVE_DIR = os.getenv('FSMM_SAVE_DIR', os.path.join(_PROJECT_ROOT, 'results'))
_DEFAULT_HATEFUL_MEMES_IMG_DIR = os.getenv('HATEFUL_MEMES_IMG_DIR', os.path.join(_PROJECT_ROOT, 'data', 'hateful_memes', 'img'))


# ══════════════════════════════════════════════════════════════════════════════
# GPU 优化配置
# ══════════════════════════════════════════════════════════════════════════════

def setup_gpu_optimization() -> None:
    """
    配置 GPU 优化设置，优先使用 GPU 进行训练加速。
    1. cudnn.benchmark: 让 cuDNN 自动选择最优卷积算法
    2. cudnn.deterministic: 关闭以提升速度（仅调试时开启）
    3. GPU 内存碎片整理
    4. 多 GPU 支持（如果可用）
    """
    if torch.cuda.is_available():
        # 让 cuDNN 在多种卷积算法中选择最快的
        torch.backends.cudnn.benchmark = True

        # 多 GPU 时选择内存最充足的 GPU
        if torch.cuda.device_count() > 1:
            # 获取每个 GPU 的显存
            gpu_memories = []
            for i in range(torch.cuda.device_count()):
                mem_info = torch.cuda.get_device_properties(i).total_memory
                gpu_memories.append((i, mem_info))
                print(f"[GPU] GPU {i}: {torch.cuda.get_device_name(i)} - {mem_info / 1024**3:.1f} GB")

            # 选择显存最大的 GPU
            best_gpu = max(gpu_memories, key=lambda x: x[1])[0]
            if best_gpu != 0:
                torch.cuda.set_device(best_gpu)
                print(f"[GPU] 优先使用 GPU {best_gpu} (最大显存)")

        # 打印 GPU 信息
        print(f"[GPU] CUDA 可用: {torch.version.cuda}")
        print(f"[GPU] GPU 数量: {torch.cuda.device_count()}")
        print(f"[GPU] 当前 GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
        print(f"[GPU] AMP (混合精度): 启用")
        print(f"[GPU] cuDNN benchmark: 启用 (自动选择最优算法)")
    else:
        print("[CPU] CUDA 不可用，使用 CPU 训练（建议配置 GPU 以加速训练）")


def get_optimal_device() -> torch.device:
    """
    获取最优设备，优先使用 GPU。
    Returns:
        torch.device: 可用的最优设备
    """
    if torch.cuda.is_available():
        # 多 GPU 时选择负载最低（显存剩余最多）的 GPU
        if torch.cuda.device_count() == 1:
            return torch.device("cuda:0")

        # 简单策略：选择第一个 GPU，实际应用中可监控显存使用
        return torch.device("cuda:0")
    return torch.device("cpu")


def clear_gpu_memory() -> None:
    """清理 GPU 内存碎片"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ══════════════════════════════════════════════════════════════════════════════
# 默认配置
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_CONFIG: dict = {
    # ========== 训练效率优化 ==========
    "batch_size": 32,                    # 原始值8，增大4倍以提高GPU利用率
    "gradient_accumulation_steps": 4,    # 梯度累积，有效batch=128
    "use_amp": True,                    # 启用混合精度训练(AMP)，加速2-3倍
    "num_workers": 4,                   # 数据加载并行进程数
    "prefetch_factor": 2,               # 每个worker预取的batch数

    # ========== 训练参数 ==========
    "num_epochs": 15,                    # 优化：从 5 提升到 15，提升模型收敛性
    "learning_rate": 3e-4,              # 增大lr配合大batch训练
    "weight_decay": 0.01,               # 权重衰减
    "warmup_steps": 100,                 # 学习率预热步数
    "early_stopping_patience": 5,       # 早停耐心值，防止过拟合

    # ========== 模型结构 ==========
    "num_classes": 2,
    "dim": 768,
    "use_lightweight_model": False,     # 可选：使用轻量模型(DistilBERT+减小ViT)

    # ========== 多语言支持 ==========
    "text_encoder_type": "xlm-roberta",  # 文本编码器类型:
                                           # - "bert-base-uncased": 仅英文
                                           # - "bert-base-multilingual-cased": 多语言(104种)
                                           # - "xlm-roberta": XLM-RoBERTa (推荐，支持100+语言含中文)
                                           # - "hfl/chinese-roberta-wwm-ext": 中文专用

    # ========== 数据集配置 ==========
    "save_dir": _DEFAULT_SAVE_DIR,
    "use_hateful_memes": True,
    "use_flickr30k": True,
    "use_coco": True,
    "max_samples_per_dataset": 5000,
    "hateful_memes_img_dir": _DEFAULT_HATEFUL_MEMES_IMG_DIR,
    "train_val_split": 0.1,             # 验证集比例（新增）

    # ========== 实验开关（调试用）==========
    "run_ablation": False,               # 默认关闭，加快主训练速度
    "run_visualization": False,
    "run_baseline_comparison": False,
    "run_fewshot": False,               # 少样本实验（独立运行）
}


# 多语言配置映射
TEXT_ENCODER_MODELS = {
    # 英文专用
    "bert-base-uncased": {
        "tokenizer": "bert-base-uncased",
        "model": "bert-base-uncased",
        "lang": "en",
        "supports_chinese": False,
    },
    # 多语言 BERT (支持 104 种语言，含中文)
    "bert-base-multilingual-cased": {
        "tokenizer": "bert-base-multilingual-cased",
        "model": "bert-base-multilingual-cased",
        "lang": "multilingual",
        "supports_chinese": True,
    },
    # XLM-RoBERTa (推荐，支持 100+ 语言，含中文，效果更好)
    "xlm-roberta": {
        "tokenizer": "xlm-roberta-base",
        "model": "xlm-roberta-base",
        "lang": "multilingual",
        "supports_chinese": True,
    },
    # 中文 RoBERTa (哈工大出品，中文效果最好)
    "chinese-roberta": {
        "tokenizer": "hfl/chinese-roberta-wwm-ext",
        "model": "hfl/chinese-roberta-wwm-ext",
        "lang": "zh",
        "supports_chinese": True,
    },
}


def get_text_encoder_config(config: dict) -> dict:
    """
    根据配置获取文本编码器的具体配置

    Args:
        config: 完整配置字典

    Returns:
        包含 tokenizer 名称、model 名称、语言支持的字典
    """
    encoder_type = config.get("text_encoder_type", "xlm-roberta")
    return TEXT_ENCODER_MODELS.get(encoder_type, TEXT_ENCODER_MODELS["xlm-roberta"])
