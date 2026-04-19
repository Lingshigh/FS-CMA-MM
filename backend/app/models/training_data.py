"""
训练数据数据库模型
用于存储少样本学习的标注数据
"""
from datetime import datetime
from typing import Optional
from sqlalchemy import String, Boolean, DateTime, Integer, Text, ForeignKey, LargeBinary
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class TrainingData(Base):
    """
    训练数据模型

    存储用户上传的标注数据，用于少样本学习和模型微调。
    支持纯文本和文本-图像对标注。
    """
    __tablename__ = "training_data"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    # 文本内容
    text: Mapped[str] = mapped_column(Text, nullable=False)

    # 图像数据（可选，存储为base64或文件路径）
    image_data: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # base64编码
    image_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    image_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # 标注标签
    label: Mapped[str] = mapped_column(String(50), nullable=False)  # "hateful", "non_hateful" 或自定义
    label_cn: Mapped[str] = mapped_column(String(100), default="")  # 中文标签

    # 置信度（标注质量）
    confidence: Mapped[float] = mapped_column(Integer, default=100)  # 0-100%

    # 数据来源
    source: Mapped[str] = mapped_column(String(100), default="user_upload")  # user_upload, system, import
    dataset_source: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # 原始数据集来源

    # 数据状态
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)  # 是否已验证
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)  # 是否活跃可用

    # 元数据
    language: Mapped[str] = mapped_column(String(10), default="zh")  # 文本语言
    category: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # 分类类别
    tags: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON格式标签

    # 关联用户
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    # lazy='raise' 防止意外懒加载，在异步上下文中会导致错误
    user = relationship("User", backref="training_data", lazy='raise')

    # 使用次数统计
    times_used: Mapped[int] = mapped_column(Integer, default=0)  # 被训练使用的次数

    # 时间戳
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<TrainingData id={self.id} text={self.text[:50]}... label={self.label}>"

    def to_dict(self) -> dict:
        """转换为字典格式，便于JSON序列化"""
        return {
            "id": self.id,
            "text": self.text,
            "has_image": bool(self.image_data or self.image_path),
            "label": self.label,
            "label_cn": self.label_cn,
            "confidence": self.confidence,
            "source": self.source,
            "dataset_source": self.dataset_source,
            "is_verified": self.is_verified,
            "language": self.language,
            "category": self.category,
            "tags": self.tags,
            "user_id": self.user_id,
            "times_used": self.times_used,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class TrainingSession(Base):
    """
    训练会话模型

    记录模型训练的历史会话，用于追踪训练过程和结果。
    """
    __tablename__ = "training_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    # 训练配置
    session_name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 训练参数
    model_type: Mapped[str] = mapped_column(String(100), default="fscmamm")  # 模型类型
    num_epochs: Mapped[int] = mapped_column(Integer, default=5)
    learning_rate: Mapped[float] = mapped_column(Integer, default=5e-5)  # 存储为整数，实际需除以1e5
    batch_size: Mapped[int] = mapped_column(Integer, default=8)

    # 数据统计
    num_samples: Mapped[int] = mapped_column(Integer, default=0)  # 训练样本数
    data_source_filter: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # 数据筛选条件

    # 训练结果
    accuracy: Mapped[Optional[float]] = mapped_column(Integer, nullable=True)  # 准确率 * 100
    loss: Mapped[Optional[float]] = mapped_column(Integer, nullable=True)  # 损失值 * 1000
    best_epoch: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # 模型文件
    model_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)  # 模型保存路径
    checkpoint_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)  # 检查点路径

    # 状态
    status: Mapped[str] = mapped_column(String(50), default="pending")  # pending, running, completed, failed
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 进度
    current_epoch: Mapped[int] = mapped_column(Integer, default=0)
    progress_percentage: Mapped[int] = mapped_column(Integer, default=0)  # 0-100

    # 时间记录
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # 关联用户
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    user = relationship("User", backref="training_sessions")

    def __repr__(self) -> str:
        return f"<TrainingSession id={self.id} name={self.session_name} status={self.status}>"

    def to_dict(self) -> dict:
        """转换为字典格式，便于JSON序列化"""
        return {
            "id": self.id,
            "session_name": self.session_name,
            "description": self.description,
            "model_type": self.model_type,
            "num_epochs": self.num_epochs,
            "learning_rate": self.learning_rate / 1e5 if self.learning_rate else None,
            "batch_size": self.batch_size,
            "num_samples": self.num_samples,
            "accuracy": self.accuracy / 100 if self.accuracy else None,
            "loss": self.loss / 1000 if self.loss else None,
            "best_epoch": self.best_epoch,
            "model_path": self.model_path,
            "status": self.status,
            "current_epoch": self.current_epoch,
            "progress_percentage": self.progress_percentage,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "user_id": self.user_id,
        }