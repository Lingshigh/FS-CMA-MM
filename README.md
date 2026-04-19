# FS-CMA-MM: Hate Speech Detection

> 基于少样本跨模态注意力多模态模型的仇恨言论检测系统

[English](README_EN.md) | 中文

## 项目简介

本项目实现了一个基于 **FS-CMA-MM (Few-Shot Cross-Modal Attention Multimodal Model)** 的仇恨言论检测系统，结合图像和文本两种模态进行多模态理解。系统采用 ViT + BERT 双编码器架构，通过跨模态注意力机制实现图文对齐和融合。

### 核心特性

- **多模态融合**: 结合 Vision Transformer (ViT) 和 BERT 进行跨模态学习
- **少样本学习**: 支持在有限标注数据下进行有效训练
- **双向注意力**: Text→Image 和 Image→Text 双向跨模态注意力机制
- **混合精度训练**: AMP 加速，GPU 内存优化
- **多种实验工具**: 消融实验、基线对比、t-SNE 可视化

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        Frontend (Web)                       │
│              hate-detection.html | login.html               │
└─────────────────────────────┬───────────────────────────────┘
                              │ REST API
┌─────────────────────────────▼───────────────────────────────┐
│                      FastAPI Backend                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │   Auth API   │  │ Detection API │  │ Training API │    │
│  └──────────────┘  └──────────────┘  └──────────────┘    │
└─────────────────────────────┬───────────────────────────────┘
                              │
┌─────────────────────────────▼───────────────────────────────┐
│                      ML Module (ml/)                          │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐           │
│  │  Models    │  │  Trainers  │  │  Metrics   │           │
│  │ FSCMAMM    │  │ModelTrainer│  │ 评估指标    │           │
│  └────────────┘  └────────────┘  └────────────┘           │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐           │
│  │  Dataset   │  │Visualization│ │ Experiments│           │
│  │ 数据加载    │  │注意力/t-SNE │  │消融/少样本  │           │
│  └────────────┘  └────────────┘  └────────────┘           │
└─────────────────────────────────────────────────────────────┘
```

## 模型架构

```
                    ┌─────────────────┐
                    │   Input Image   │
                    │   (224x224x3)   │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │   ViT Encoder   │
                    │ img_feat (1,D)  │
                    └────────┬────────┘
                             │
┌──────────────┐             │             ┌──────────────┐
│ Input Text   │             │             │ Cross-Modal  │
│ (tokenized)   │             │             │  Attention   │
└───────┬──────┘             │             └──────▲───────┘
        │                   │                    │
┌───────▼──────┐     ┌──────┴───────┐     ┌───────┴───────┐
│ BERT Encoder  │◄────│ Bi-directional│────►│    Fusion    │
│text_feat(L,D) │     │   Attention   │     │  (Concat+MLP)│
└───────────────┘     └──────────────┘     └───────┬───────┘
                                                     │
                                            ┌────────▼────────┐
                                            │    Classifier   │
                                            │  (Hateful/Not)  │
                                            └─────────────────┘
```

## 目录结构

```
毕设/
├── backend/
│   ├── app/
│   │   ├── core/          # 核心配置、安全、依赖注入
│   │   ├── models/        # 数据库模型 (SQLAlchemy)
│   │   ├── routers/       # API 路由 (auth, user, detection, training)
│   │   ├── schemas/       # Pydantic 数据模型
│   │   ├── services/      # 业务逻辑服务
│   │   ├── config.py      # 应用配置
│   │   ├── database.py    # 数据库连接
│   │   └── main.py        # FastAPI 应用入口
│   ├── ml/                 # 机器学习核心模块
│   │   ├── config.py      # 训练配置、GPU 优化
│   │   ├── dataset.py     # 数据集加载与预处理
│   │   ├── metrics.py     # 评估指标工具
│   │   ├── models/        # 模型定义
│   │   │   ├── architecture.py  # FSCMAMM, CrossModalAttention
│   │   │   └── losses.py         # FocalLoss, LabelSmoothedCE
│   │   ├── trainers/      # 训练器
│   │   │   └── trainer.py # ModelTrainer 主训练器
│   │   ├── visualization/ # 可视化工具
│   │   │   ├── attention.py    # AttentionVisualizer
│   │   │   └── features.py     # FeatureVisualizer (t-SNE)
│   │   └── experiments/    # 实验工具
│   │       ├── ablation.py     # 消融实验
│   │       ├── baseline.py     # 基线对比
│   │       └── fewshot.py      # 少样本实验
│   └── run.py             # 服务启动入口
├── frontend/
│   ├── index.html         # 首页/仪表盘
│   ├── hate-detection.html # 仇恨言论检测主页面
│   ├── login.html         # 登录页面
│   ├── register.html       # 注册页面
│   ├── profile.html       # 用户资料页
│   └── portfolio.html     # 训练记录页
└── requirements.txt       # Python 依赖
```

## 快速开始

### 环境要求

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ (GPU 训练)
- Node.js 18+ (前端)

### 安装

```bash
# 克隆项目
git clone https://github.com/yourusername/fs-cma-mm-hate-detection.git
cd fs-cma-mm-hate-detection

# 安装后端依赖
cd backend
pip install -r requirements.txt

# 配置环境变量 (可选)
export HF_HOME=/path/to/huggingface/cache
export TORCH_HOME=/path/to/torch/cache
```

### 启动服务

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

访问 `http://localhost:8000/毕设/docs` 查看 API 文档。

### 启动前端

直接用浏览器打开 `frontend/hate-detection.html`

## API 接口

| 接口 | 方法 | 描述 |
|------|------|------|
| `/api/auth/register` | POST | 用户注册 |
| `/api/auth/login` | POST | 用户登录 |
| `/api/detection/detect` | POST | 仇恨言论检测 |
| `/api/training/start` | POST | 启动模型训练 |
| `/api/training/status/{task_id}` | GET | 获取训练状态 |

## ML 模块使用

```python
from ml import ModelTrainer, FSCMAMM, DEFAULT_CONFIG
from ml.dataset import load_and_prepare_datasets

# 方式一：使用默认配置训练
trainer = ModelTrainer(DEFAULT_CONFIG)
best_acc = trainer.train()

# 方式二：自定义配置
config = {
    **DEFAULT_CONFIG,
    "num_epochs": 20,
    "batch_size": 16,
    "learning_rate": 1e-4,
}
trainer = ModelTrainer(config)
trainer.train()

# 方式三：单独使用模型
from ml.models import FSCMAMM
model = FSCMAMM(num_classes=2, dim=768)
```

## 数据集

系统使用以下数据集进行训练：

- **Hateful Memes** - Facebook 发布的图文仇恨言论数据集
- **Flickr30k** - 图文描述数据集（作为负样本来源）
- **Hate Speech Detection** - 纯文本仇恨言论数据集

## 实验工具

### 消融实验

```python
from ml.experiments import AblationExperiment

exp = AblationExperiment(save_dir="../results")
exp.run(train_loader, device, config, use_amp=True)
```

### 基线对比

```python
from ml.experiments import BaselineComparison

bc = BaselineComparison(save_dir="./results")
bc.run()
```

### 少样本实验

```python
from ml.experiments import FewShotExperiment

exp = FewShotExperiment(save_dir="./results")
exp.run(full_dataset, device, config)
```

### 可视化

```python
from ml.visualization import AttentionVisualizer, FeatureVisualizer

# 注意力热力图
attn_viz = AttentionVisualizer(save_dir="./results")
attn_viz.visualize(model, dataloader, device)

# t-SNE 特征分布
feat_viz = FeatureVisualizer(save_dir="./results")
feat_viz.visualize(model, dataloader, device)
```

## 技术栈

### 后端

- **FastAPI** - 高性能 Web 框架
- **SQLAlchemy** - ORM 数据库访问
- **Pydantic** - 数据验证
- **PyTorch** - 深度学习框架
- **Transformers** - BERT 分词器和预训练模型
- **ViT** - Vision Transformer

### 前端

- **HTML5/CSS3/JavaScript** - 原生前端
- **Chart.js** - 数据可视化
- **Markdown** - 文档渲染

### 基础设施

- **SQLite** - 默认数据库
- **Uvicorn** - ASGI 服务器
- **Python-dotenv** - 环境变量管理

## 配置说明

主要配置项 (`backend/app/config.py`):

| 配置项 | 默认值 | 描述 |
|--------|--------|------|
| `APP_NAME` | FS-CMA-MM Hate Detection | 应用名称 |
| `ML_DEVICE` | auto | 训练设备 (cuda/cpu/auto) |
| `MODEL_PATH` | - | 预训练模型路径 |
| `MAX_IMAGE_SIZE` | 5MB | 图片大小限制 |
| `CORS_ORIGINS` | * | 跨域白名单 |

## 性能

在 Hateful Memes 测试集上的预期性能：

| 指标 | 数值 |
|------|------|
| Accuracy | ~87.6% |
| Precision | ~0.86 |
| Recall | ~0.89 |
| F1 | ~0.87 |

## 贡献

欢迎提交 Issue 和 Pull Request！

## 许可证

MIT License

## 致谢

- Facebook AI - [Hateful Memes Dataset](https://arxiv.org/abs/2005.04790)
- Hugging Face - [Transformers Library](https://huggingface.co/transformers/)
- Anthony S. - [ViT PyTorch](https://github.com/lucidrains/vit-pytorch)
