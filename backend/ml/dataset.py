"""
ml/dataset.py
数据集加载、预处理、图像工具函数
支持多语言：中文、英文、多语言模型
"""
from __future__ import annotations

import os
import random
from io import BytesIO
from typing import Optional

import numpy as np
import requests
import torch
from datasets import Dataset, concatenate_datasets, load_dataset, Features, Value
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, Resize, ToTensor, RandomResizedCrop, RandomHorizontalFlip, ColorJitter, RandomRotation

# 设置 HuggingFace 离线模式，避免网络连接
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ══════════════════════════════════════════════════════════════════════════════
# 全局预处理器（懒加载 + Windows 多进程兼容）
# ══════════════════════════════════════════════════════════════════════════════

_tokenizer = None
_transform = None
_global_config = None  # 多进程 worker 共享配置


def _get_tokenizer(config: dict = None) -> "PreTrainedTokenizer":
    """
    懒加载分词器（全局单例），根据配置选择合适的分词器

    Args:
        config: 配置字典，包含 text_encoder_type

    Returns:
        对应的分词器实例
    """
    global _tokenizer

    if _tokenizer is None or (_tokenizer is not None and _tokenizer is not _get_tokenizer.__cached_tokenizer):
        # 根据配置获取 tokenizer 名称
        encoder_type = (config or {}).get("text_encoder_type", "xlm-roberta")

        from .config import TEXT_ENCODER_MODELS
        encoder_config = TEXT_ENCODER_MODELS.get(encoder_type, TEXT_ENCODER_MODELS["xlm-roberta"])
        tokenizer_name = encoder_config["tokenizer"]

        print(f"[TOKENIZER] 加载分词器: {tokenizer_name}")

        # 根据不同的 tokenizer 类型使用不同的加载方式
        if "xlm-roberta" in tokenizer_name:
            from transformers import XLMRobertaTokenizer
            _tokenizer = XLMRobertaTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        elif "hfl/chinese" in tokenizer_name or "chinese" in tokenizer_name:
            from transformers import BertTokenizer
            _tokenizer = BertTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        elif "multilingual" in tokenizer_name:
            from transformers import BertTokenizer
            _tokenizer = BertTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        else:
            from transformers import BertTokenizer
            _tokenizer = BertTokenizer.from_pretrained(tokenizer_name, local_files_only=True, use_fast=False)

        _get_tokenizer.__cached_tokenizer = _tokenizer

    return _tokenizer


_get_tokenizer.__cached_tokenizer = None


def _get_transform() -> Compose:
    """懒加载图像变换管道（全局单例）

    数据增强策略:
    - RandomResizedCrop(224, scale=(0.8, 1.0)): 随机裁剪 80%-100% 区域并缩放到 224x224
    - RandomHorizontalFlip(p=0.5): 50% 概率水平翻转
    - ColorJitter: 亮度/对比度/饱和度/色调随机变化
    - RandomRotation(degrees=10): 随机旋转 ±10 度
    """
    global _transform
    if _transform is None:
        _transform = Compose([
            RandomResizedCrop(224, scale=(0.8, 1.0)),
            RandomHorizontalFlip(p=0.5),
            ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            RandomRotation(degrees=10),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return _transform


# ══════════════════════════════════════════════════════════════════════════════
# 图像工具函数
# ══════════════════════════════════════════════════════════════════════════════

def load_image_from_url(url: str, max_retries: int = 3) -> Optional[Image.Image]:
    """
    从 URL 加载图像，带重试机制。
    Args:
        url:         图像 URL
        max_retries: 最大重试次数
    Returns:
        PIL.Image（RGB 模式），失败返回 None
    """
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            return Image.open(BytesIO(resp.content)).convert("RGB")
        except Exception as exc:
            if attempt == max_retries - 1:
                print(f"[WARN] 图像加载失败 ({url}): {exc}")
    return None


def _load_single_image(img_data, config: dict) -> torch.Tensor:
    """
    将单条数据中的图像字段转换为模型输入张量。
    支持：
      - str (http URL)     → 从网络加载
      - str (绝对路径)      → 直接从绝对路径加载
      - str (本地文件名)    → 从 hateful_memes_img_dir 加载
      - PIL.Image.Image    → 直接转换
      - 其他               → 黑色占位图像

    Returns:
        形状为 (3, 224, 224) 的 float32 张量
    """
    transform = _get_transform()
    try:
        if isinstance(img_data, str):
            # 兼容 "img/xxxxx.png" 格式
            if img_data.startswith("img/"):
                img_data = img_data[4:]

            # 占位符图像（用于纯文本数据集如 Hate Speech Detection）
            if img_data == "__placeholder__" or img_data == "__null__":
                img = Image.new("RGB", (224, 224), color=(128, 128, 128))
            elif img_data.startswith("http"):
                img = load_image_from_url(img_data) or Image.new("RGB", (224, 224))
            elif os.path.isabs(img_data):
                # 绝对路径，直接使用
                img = (
                    Image.open(img_data).convert("RGB")
                    if os.path.exists(img_data)
                    else Image.new("RGB", (224, 224))
                )
            else:
                # 相对路径，从 hateful_memes_img_dir 加载
                full_path = os.path.join(config["hateful_memes_img_dir"], img_data)
                img = (
                    Image.open(full_path).convert("RGB")
                    if os.path.exists(full_path)
                    else Image.new("RGB", (224, 224))
                )
        elif isinstance(img_data, Image.Image):
            img = img_data.convert("RGB")
        else:
            img = Image.new("RGB", (224, 224))

        return transform(img)

    except Exception as exc:
        print(f"[WARN] 图像处理异常: {exc}")
        return torch.zeros(3, 224, 224)


# ══════════════════════════════════════════════════════════════════════════════
# 数据集工具函数
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_function(examples: dict, config: dict) -> dict:
    """
    HuggingFace Dataset 批量预处理函数（图像 + 文本联合处理）。

    自动根据配置选择合适的 tokenizer，支持中英文多语言。

    Args:
        examples: Dataset batch，含 "img" / "text" / "label" 字段
        config:   包含 hateful_memes_img_dir、text_encoder_type 等配置

    Returns:
        含 pixel_values / input_ids / attention_mask / labels 的字典
    """
    pixel_values = [
        _load_single_image(img, config) for img in examples["img"]
    ]

    # 根据配置获取合适的 tokenizer
    tokenizer = _get_tokenizer(config)

    # 使用 tokenizer 处理文本
    texts = tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    return {
        "pixel_values": pixel_values,
        "input_ids": texts["input_ids"],
        "attention_mask": texts["attention_mask"],
        "labels": examples["label"],
    }


def _preprocess_wrapper(examples: dict) -> dict:
    """
    多进程兼容的全局预处理包装器。
    在 Windows 平台 num_workers > 0 时，lambda 无法被 pickle，
    故通过全局变量 _global_config 传递配置。
    """
    assert _global_config is not None, \
        "_global_config 未初始化，请在调用前设置 _global_config = config"
    return preprocess_function(examples, _global_config)


def collate_fn(batch: list[dict]) -> dict:
    """
    DataLoader 自定义 collate 函数，将 list-of-dict 合并为 batch 张量。
    """
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.tensor([b["labels"] for b in batch]),
    }


def _build_negative_samples(items: list[dict], n: int) -> list[dict]:
    """
    构建文本-图像错配的负样本（label=0）。
    Args:
        items: 正样本列表，每项含 "img" / "text" / "dataset_source"
        n:     生成数量上限
    Returns:
        负样本列表
    """
    negatives = []
    indices = list(range(len(items)))
    for i in range(min(len(items), n)):
        # 随机选取不同索引，确保图文不匹配
        j = random.choice([k for k in indices if k != i])
        negatives.append({
            "img": items[i]["img"],
            "text": items[j]["text"],
            "label": 0,
            "dataset_source": items[i]["dataset_source"],
        })
    return negatives


def load_and_prepare_datasets(config: dict) -> Dataset:
    """
    加载并合并三个数据集：Hateful Memes / Flickr30k / Hate Speech Detection。
    流程：
      1. 按 config 开关分别加载
      2. 为非仇恨数据集构建错配负样本
      3. 合并、打乱后返回

    Args:
        config: 包含数据集开关和路径的配置字典

    Returns:
        合并后的 HuggingFace Dataset
    """
    datasets_to_combine: list = []
    dataset_info: list[tuple[str, int]] = []

    # ── 1. Hateful Memes ──────────────────────────────────────────────────────
    if config.get("use_hateful_memes"):
        print("\n📊 Loading Hateful Memes dataset...")
        hm = None
        for ds_name in ("limjiayi/hateful_memes_expanded", "facebook/hateful_memes"):
            try:
                hm = load_dataset(ds_name, split="train")
                print(f"  ✓ 使用数据源: {ds_name}")
                break
            except Exception:
                continue

        if hm is not None:
            n = min(len(hm), config["max_samples_per_dataset"])
            hm = hm.select(range(n))
            hm = hm.map(lambda x: {"dataset_source": "hateful_memes"}, batched=False)
            datasets_to_combine.append(hm)
            dataset_info.append(("Hateful Memes", len(hm)))
            print(f"  ✓ 加载 {len(hm)} 条样本")
        else:
            print("  ⚠️ Hateful Memes 全部源加载失败，已跳过")

    # ── 2. Flickr30k (本地加载) ──────────────────────────────────────────────────────────
    if config.get("use_flickr30k"):
        print("\n📊 Loading Flickr30k dataset from local path...")
        flickr30k_local_path = r"D:\hf_cache\archive"
        captions_file = os.path.join(flickr30k_local_path, "captions.txt")
        images_dir = os.path.join(flickr30k_local_path, "flickr30k_images")

        try:
            # 读取本地 captions.txt 文件
            captions_data = {}
            with open(captions_file, 'r', encoding='utf-8') as f:
                next(f)  # 跳过表头 "image_name,comment_number,comment"
                for line in f:
                    parts = line.strip().split(",", 2)
                    if len(parts) >= 3:
                        image_name, comment_number, comment = parts
                        if image_name not in captions_data:
                            captions_data[image_name] = []
                        captions_data[image_name].append(comment)

            print(f"  ✓ 加载 captions.txt 成功，共 {len(captions_data)} 张图片")

            # 构建数据集
            positives = []
            image_names = list(captions_data.keys())
            max_samples = min(len(image_names), config["max_samples_per_dataset"])

            from tqdm import tqdm
            for img_name in tqdm(image_names[:max_samples], desc="  Processing Flickr30k"):
                img_path = os.path.join(images_dir, img_name)
                # 检查图片是否存在
                if os.path.exists(img_path):
                    captions = captions_data[img_name]
                    # Flickr30k 是正常言论数据集，label=0
                    positives.append({
                        "img": img_path,  # 使用本地路径
                        "text": captions[0] if captions else img_name,
                        "label": 0,  # 正常言论
                        "dataset_source": "flickr30k",
                    })

            if not positives:
                print("  ⚠️ Flickr30k 没有找到有效的图片，跳过该数据集")
            else:
                negatives = _build_negative_samples(positives, n=min(1000, len(positives)))
                all_data = positives + negatives

                # 使用 map 确保 img 字段为字符串类型，不被自动解码为图像
                ds = Dataset.from_list([{**item, "img": str(item["img"])} for item in all_data])
                ds = ds.cast(Features({
                    "img": Value("string"),
                    "text": Value("string"),
                    "label": Value("int64"),
                    "dataset_source": Value("string"),
                }))
                datasets_to_combine.append(ds)
                dataset_info.append(("Flickr30k", len(ds)))
                print(f"  ✓ 加载 {len(ds)} 条样本（含 {len(negatives)} 条负样本）")

        except Exception as e:
            print(f"  ⚠️ Flickr30k 本地加载失败: {str(e)}")
            print("  → 将跳过该数据集")

    # ── 3. Hate Speech Detection curated Dataset ────────────────────────────────
    if config.get("use_coco"):  # 复用 use_coco 配置开关
        print("\n📊 Loading Hate Speech Detection curated Dataset...")
        hate_speech_csv_path = r"D:\hf_cache\Hate Speech Detection curated Dataset\HateSpeechDataset.csv"

        try:
            import pandas as pd
            df = pd.read_csv(hate_speech_csv_path)
            print(f"  ✓ 数据集加载成功，共 {len(df)} 条记录")

            # 统计标签分布
            label_counts = df['Label'].value_counts()
            print(f"  标签分布: 正常(0)={label_counts.get(0, 0)}, 仇恨(1)={label_counts.get(1, 0)}")

            # 创建占位图像（灰度图，224x224）
            placeholder_img = Image.new("RGB", (224, 224), color=(128, 128, 128))

            # 构建数据集
            samples = []

            # 采样控制
            max_samples = min(config["max_samples_per_dataset"], len(df))
            df_sampled = df.sample(n=max_samples, random_state=42)

            from tqdm import tqdm
            for idx, row in tqdm(df_sampled.iterrows(), desc="  Processing Hate Speech Dataset", total=len(df_sampled)):
                text = str(row['Content']) if pd.notna(row['Content']) else ""
                label = int(row['Label'])

                if len(text.strip()) == 0:
                    continue

                samples.append({
                    "img": placeholder_img,
                    "text": text,
                    "label": label,
                    "dataset_source": "hate_speech_curated",
                })

            # 构建负样本（图文错配）
            positive_samples = [s for s in samples if s["label"] == 1]
            negative_text_samples = [s for s in samples if s["label"] == 0]

            # 为正样本创建错配负样本
            mismatched_negatives = []
            for i, pos_sample in enumerate(positive_samples[:min(1000, len(positive_samples))]):
                # 随机选取一个负样本的文本
                if negative_text_samples:
                    neg_text_sample = random.choice(negative_text_samples)
                    mismatched_negatives.append({
                        "img": "__placeholder__",  # 使用字符串占位符
                        "text": neg_text_sample["text"],
                        "label": 0,
                        "dataset_source": "hate_speech_curated",
                    })

            # 合并正负样本，将 PIL Image 转换为字符串占位符
            all_samples = [{**s, "img": "__placeholder__"} for s in samples] + mismatched_negatives

            features = Features({
                "img": Value("string"),
                "text": Value("string"),
                "label": Value("int64"),
                "dataset_source": Value("string"),
            })
            ds = Dataset.from_list(all_samples)
            ds = ds.cast(features)
            datasets_to_combine.append(ds)
            dataset_info.append(("Hate Speech Detection", len(ds)))
            print(f"  ✓ 加载 {len(ds)} 条样本（含 {len(mismatched_negatives)} 条错配负样本）")

        except Exception as e:
            print(f"  ⚠️ Hate Speech Detection 数据集加载失败: {e}")
            print("  → 跳过该数据集，继续使用其他数据集")

    # ── 合并 ──────────────────────────────────────────────────────────────────
    if not datasets_to_combine:
        raise ValueError("所有数据集均加载失败，请检查网络或本地路径！")

    combined = concatenate_datasets(datasets_to_combine).shuffle(seed=42)

    print(f"\n✅ 数据集合并完成，总样本数: {len(combined)}")
    print("📋 数据集构成：")
    for name, count in dataset_info:
        pct = count / len(combined) * 100
        print(f"  • {name:<20} {count:>6} 条  ({pct:.1f}%)")

    return combined
