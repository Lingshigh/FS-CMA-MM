"""
训练数据相关的Pydantic模型
"""
import json
from datetime import datetime
from typing import Optional, List, Any, Dict, Union
from pydantic import BaseModel, Field, model_validator, computed_field


class TrainingDataBase(BaseModel):
    """训练数据基础模型"""
    text: str = Field(..., description="文本内容")
    label: str = Field(..., description="标签：hateful 或 non_hateful")
    label_cn: Optional[str] = Field(default="", description="中文标签")
    image_data: Optional[str] = Field(default=None, description="Base64编码的图片数据")
    image_filename: Optional[str] = Field(default=None, description="图片文件名")
    image_path: Optional[str] = Field(default=None, description="图片文件路径")
    confidence: Optional[float] = Field(default=100, ge=0, le=100, description="标注置信度")
    source: Optional[str] = Field(default="user_upload", description="数据来源")
    dataset_source: Optional[str] = Field(default=None, description="原始数据集来源")
    language: Optional[str] = Field(default="zh", description="文本语言")
    category: Optional[str] = Field(default=None, description="分类类别")
    tags: Optional[List[str]] = Field(default=None, description="标签列表")

    @model_validator(mode='before')
    @classmethod
    def parse_tags_and_confidence(cls, data: Any) -> Any:
        """解析 tags 字段（可能是 JSON 字符串）和 confidence 字段类型"""
        if isinstance(data, dict):
            # 处理 tags 字段 - 可能存储为 JSON 字符串
            if 'tags' in data and isinstance(data['tags'], str):
                try:
                    data['tags'] = json.loads(data['tags']) if data['tags'] else None
                except json.JSONDecodeError:
                    data['tags'] = None
            # 处理 confidence 字段 - 从数据库可能是 int 或 float
            if 'confidence' in data and data['confidence'] is not None:
                data['confidence'] = float(data['confidence'])
        return data


class TrainingDataCreate(TrainingDataBase):
    """创建训练数据的请求模型"""
    pass


class TrainingDataUpdate(BaseModel):
    """更新训练数据的请求模型"""
    text: Optional[str] = None
    label: Optional[str] = None
    label_cn: Optional[str] = None
    image_data: Optional[str] = None
    confidence: Optional[int] = None
    is_verified: Optional[bool] = None
    is_active: Optional[bool] = None
    category: Optional[str] = None
    tags: Optional[List[str]] = None


class TrainingDataResponse(TrainingDataBase):
    """训练数据响应模型"""
    id: int
    is_verified: bool
    is_active: bool
    times_used: int
    user_id: Optional[int]
    created_at: datetime
    updated_at: datetime

    # 计算属性：是否有图片
    @computed_field
    @property
    def has_image(self) -> bool:
        return bool(self.image_data or self.image_path)

    model_config = {"from_attributes": True}


class TrainingDataBatchCreate(BaseModel):
    """批量创建训练数据的请求模型"""
    items: List[TrainingDataCreate] = Field(..., description="训练数据列表")
    source: Optional[str] = Field(default="batch_upload", description="批量数据来源")


class TrainingSessionCreate(BaseModel):
    """创建训练会话的请求模型"""
    session_name: str = Field(..., description="会话名称")
    description: Optional[str] = Field(default=None, description="会话描述")
    model_type: str = Field(default="fscmamm", description="模型类型")
    num_epochs: int = Field(default=5, ge=1, le=100, description="训练轮数")
    learning_rate: float = Field(default=5e-5, ge=1e-6, le=1e-2, description="学习率")
    batch_size: int = Field(default=8, ge=1, le=128, description="批次大小")
    data_filter: Optional[dict] = Field(default=None, description="数据筛选条件")
    use_all_data: bool = Field(default=True, description="是否使用所有数据")


class TrainingSessionUpdate(BaseModel):
    """更新训练会话的请求模型"""
    status: Optional[str] = None
    current_epoch: Optional[int] = None
    progress_percentage: Optional[int] = None
    accuracy: Optional[float] = None
    loss: Optional[float] = None
    best_epoch: Optional[int] = None
    model_path: Optional[str] = None
    checkpoint_path: Optional[str] = None
    error_message: Optional[str] = None
    completed_at: Optional[datetime] = None


class TrainingSessionResponse(BaseModel):
    """训练会话响应模型"""
    id: int
    session_name: str
    description: Optional[str]
    model_type: str
    num_epochs: int
    learning_rate: float
    batch_size: int
    num_samples: int
    accuracy: Optional[float]
    loss: Optional[float]
    best_epoch: Optional[int]
    model_path: Optional[str]
    checkpoint_path: Optional[str]
    status: str
    current_epoch: int
    progress_percentage: int
    error_message: Optional[str]
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    created_at: datetime
    user_id: Optional[int]

    model_config = {"from_attributes": True}

    @model_validator(mode='before')
    @classmethod
    def convert_scaled_values(cls, data: Any) -> Any:
        """转换数据库中缩放存储的值"""
        if isinstance(data, dict):
            # learning_rate 在数据库中存储为 Integer (原始值 * 1e5)
            if 'learning_rate' in data and data['learning_rate'] is not None:
                data['learning_rate'] = data['learning_rate'] / 1e5
            # accuracy 在数据库中存储为 Integer (原始值 * 100)
            if 'accuracy' in data and data['accuracy'] is not None:
                data['accuracy'] = data['accuracy'] / 100
            # loss 在数据库中存储为 Integer (原始值 * 1000)
            if 'loss' in data and data['loss'] is not None:
                data['loss'] = data['loss'] / 1000
        return data


class TrainingConfig(BaseModel):
    """训练配置模型"""
    num_epochs: int = Field(default=5, description="训练轮数")
    learning_rate: float = Field(default=5e-5, description="学习率")
    batch_size: int = Field(default=8, description="批次大小")
    use_cross_attention: bool = Field(default=True, description="是否使用跨模态注意力")
    save_dir: str = Field(default="./results", description="结果保存目录")
    device: str = Field(default="auto", description="训练设备")


class TrainingStatus(BaseModel):
    """训练状态响应模型"""
    session_id: int
    status: str
    progress: int
    current_epoch: int
    total_epochs: int
    accuracy: Optional[float]
    loss: Optional[float]
    message: Optional[str]
    estimated_time_remaining: Optional[str]


class AdvancedTrainingConfig(BaseModel):
    """高级训练配置模型 - 对应PyQt.py的训练配置"""
    # 训练效率优化
    batch_size: int = Field(default=32, ge=1, le=128, description="批次大小 (优化后默认32)")
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=16, description="梯度累积步数 (有效batch=128)")
    use_amp: bool = Field(default=True, description="启用混合精度训练(AMP)")
    num_workers: int = Field(default=4, ge=0, le=16, description="数据加载并行进程数")
    prefetch_factor: int = Field(default=2, ge=1, le=8, description="每个worker预取的batch数")

    # 训练参数
    num_epochs: int = Field(default=15, ge=1, le=100, description="训练轮数 (优化后默认15)")
    learning_rate: float = Field(default=3e-4, ge=1e-6, le=1e-2, description="学习率 (优化后默认3e-4，配合大batch)")
    weight_decay: float = Field(default=0.01, ge=0, le=1, description="权重衰减")
    warmup_steps: int = Field(default=100, ge=0, le=1000, description="学习率预热步数")
    early_stopping_patience: int = Field(default=5, ge=1, le=20, description="早停耐心值")

    # 模型结构
    dim: int = Field(default=768, ge=256, le=2048, description="模型维度")
    num_classes: int = Field(default=2, ge=2, le=10, description="分类类别数")
    use_lightweight_model: bool = Field(default=False, description="使用轻量模型 (DistilBERT+减小ViT)")

    # 数据集选择
    save_dir: str = Field(default=r"D:\FS_CMA_MM_Results", description="结果保存目录")
    use_hateful_memes: bool = Field(default=True, description="使用Hateful Memes数据集")
    use_flickr30k: bool = Field(default=True, description="使用Flickr30k数据集")
    use_coco: bool = Field(default=True, description="使用Hate Speech Detection数据集")
    max_samples_per_dataset: int = Field(default=5000, ge=100, le=50000, description="每个数据集最大样本数")
    hateful_memes_img_dir: str = Field(default=r"D:\hateful_memes\img", description="Hateful Memes图像目录")
    train_val_split: float = Field(default=0.1, ge=0, le=0.5, description="验证集比例")

    # 实验选项 (默认关闭以加快主训练速度)
    run_ablation: bool = Field(default=False, description="运行消融实验")
    run_visualization: bool = Field(default=False, description="运行可视化分析")
    run_baseline_comparison: bool = Field(default=False, description="运行基线对比")
    run_fewshot: bool = Field(default=False, description="运行少样本实验")

    model_config = {
        "json_schema_extra": {
            "example": {
                "batch_size": 32,
                "gradient_accumulation_steps": 4,
                "use_amp": True,
                "num_epochs": 15,
                "learning_rate": 3e-4,
                "weight_decay": 0.01,
                "warmup_steps": 100,
                "early_stopping_patience": 5,
                "dim": 768,
                "num_classes": 2,
                "use_lightweight_model": False,
                "save_dir": r"D:\FS_CMA_MM_Results",
                "use_hateful_memes": True,
                "use_flickr30k": True,
                "use_coco": True,
                "max_samples_per_dataset": 5000,
                "hateful_memes_img_dir": r"D:\hateful_memes\img",
                "train_val_split": 0.1,
                "run_ablation": False,
                "run_visualization": False,
                "run_baseline_comparison": False,
                "run_fewshot": False,
            }
        }
    }


class AdvancedTrainingStart(BaseModel):
    """启动高级训练的请求模型"""
    session_id: int = Field(..., description="训练会话ID")
    config: AdvancedTrainingConfig = Field(..., description="训练配置")


class ConfigValidationResult(BaseModel):
    """配置验证结果"""
    valid: bool
    errors: List[str] = []
    warnings: List[str] = []


class DatasetInfo(BaseModel):
    """数据集信息"""
    id: str
    name: str
    description: str
    url: str
    size: str
    requires_local_images: bool = False
    image_dir_key: Optional[str] = None


class DatasetsInfoResponse(BaseModel):
    """数据集信息响应"""
    datasets: List[DatasetInfo]
    default_config: Dict[str, Any]


class TrainingLogsResponse(BaseModel):
    """训练日志响应"""
    logs: List[str]
    total_count: int