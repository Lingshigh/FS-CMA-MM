"""
训练数据管理和模型训练路由
"""
from __future__ import annotations

import json
import asyncio
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete

from app.database import get_db
from app.models.training_data import TrainingData, TrainingSession
from app.models.user import User
from app.services.training_service import training_service
from app.schemas.training import (
    TrainingDataCreate,
    TrainingDataUpdate,
    TrainingDataResponse,
    TrainingDataBatchCreate,
    TrainingSessionCreate,
    TrainingSessionUpdate,
    TrainingSessionResponse,
    AdvancedTrainingConfig,
    AdvancedTrainingStart,
    ConfigValidationResult,
    DatasetsInfoResponse,
    TrainingLogsResponse,
)

router = APIRouter(prefix="/training", tags=["Training"])


# === 训练数据管理 ===

@router.post("/data", response_model=TrainingDataResponse)
async def create_training_data(
    data: TrainingDataCreate,
    db: AsyncSession = Depends(get_db),
    user_id: Optional[int] = None,  # 实际应用中应从token获取
):
    """
    创建单个训练数据
    """
    # 验证标签
    if data.label not in ["hateful", "non_hateful"]:
        raise HTTPException(
            status_code=400,
            detail="标签必须是 'hateful' 或 'non_hateful'"
        )

    # 创建训练数据对象
    db_data = TrainingData(
        text=data.text,
        label=data.label,
        label_cn=data.label_cn or ("仇恨内容" if data.label == "hateful" else "正常内容"),
        image_data=data.image_data,
        image_filename=data.image_filename,
        confidence=data.confidence,
        source=data.source,
        dataset_source=data.dataset_source,
        language=data.language,
        category=data.category,
        tags=json.dumps(data.tags) if data.tags else None,
        user_id=user_id,
    )

    db.add(db_data)
    await db.commit()
    await db.refresh(db_data)

    return db_data


@router.post("/data/batch", response_model=List[TrainingDataResponse])
async def create_training_data_batch(
    batch: TrainingDataBatchCreate,
    db: AsyncSession = Depends(get_db),
    user_id: Optional[int] = None,
):
    """
    批量创建训练数据
    """
    db_items = []
    for item in batch.items:
        # 验证标签
        if item.label not in ["hateful", "non_hateful"]:
            continue  # 跳过无效数据

        db_item = TrainingData(
            text=item.text,
            label=item.label,
            label_cn=item.label_cn or ("仇恨内容" if item.label == "hateful" else "正常内容"),
            image_data=item.image_data,
            image_filename=item.image_filename,
            confidence=item.confidence,
            source=batch.source or item.source,
            dataset_source=item.dataset_source,
            language=item.language,
            category=item.category,
            tags=json.dumps(item.tags) if item.tags else None,
            user_id=user_id,
        )
        db_items.append(db_item)

    db.add_all(db_items)
    await db.commit()

    # 刷新所有对象
    for item in db_items:
        await db.refresh(item)

    return db_items


@router.get("/data", response_model=List[TrainingDataResponse])
async def get_training_data(
    skip: int = 0,
    limit: int = 100,
    label: Optional[str] = None,
    is_verified: Optional[bool] = None,
    is_active: Optional[bool] = None,
    db: AsyncSession = Depends(get_db),
):
    """
    获取训练数据列表
    """
    # 只查询 TrainingData 本身，不加载 user 关系
    query = select(TrainingData)

    if label:
        query = query.where(TrainingData.label == label)
    if is_verified is not None:
        query = query.where(TrainingData.is_verified == is_verified)
    if is_active is not None:
        query = query.where(TrainingData.is_active == is_active)

    query = query.offset(skip).limit(limit).order_by(TrainingData.created_at.desc())

    result = await db.execute(query)
    return result.scalars().all()


@router.get("/data/{data_id}", response_model=TrainingDataResponse)
async def get_training_data_by_id(
    data_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    根据ID获取训练数据
    """
    result = await db.execute(
        select(TrainingData).where(TrainingData.id == data_id)
    )
    data = result.scalar_one_or_none()

    if not data:
        raise HTTPException(status_code=404, detail="训练数据不存在")

    return data


@router.put("/data/{data_id}", response_model=TrainingDataResponse)
async def update_training_data(
    data_id: int,
    update_data: TrainingDataUpdate,
    db: AsyncSession = Depends(get_db),
):
    """
    更新训练数据
    """
    # 检查数据是否存在
    result = await db.execute(
        select(TrainingData).where(TrainingData.id == data_id)
    )
    data = result.scalar_one_or_none()

    if not data:
        raise HTTPException(status_code=404, detail="训练数据不存在")

    # 更新字段
    update_dict = update_data.dict(exclude_unset=True)

    # 处理tags字段
    if "tags" in update_dict and update_dict["tags"] is not None:
        update_dict["tags"] = json.dumps(update_dict["tags"])

    for field, value in update_dict.items():
        setattr(data, field, value)

    await db.commit()
    await db.refresh(data)

    return data


@router.delete("/data/{data_id}")
async def delete_training_data(
    data_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    删除训练数据
    """
    result = await db.execute(
        select(TrainingData).where(TrainingData.id == data_id)
    )
    data = result.scalar_one_or_none()

    if not data:
        raise HTTPException(status_code=404, detail="训练数据不存在")

    await db.delete(data)
    await db.commit()

    return {"message": "训练数据已删除"}


@router.post("/data/upload-file")
async def upload_training_file(
    file: UploadFile = File(...),
    label: str = Form(...),
    db: AsyncSession = Depends(get_db),
    user_id: Optional[int] = None,
):
    """
    上传训练数据文件（CSV/JSON格式）
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="无效的文件")

    content = await file.read()
    file_ext = file.filename.split('.')[-1].lower()

    imported_count = 0
    error_count = 0

    if file_ext == 'csv':
        # 解析CSV文件
        import csv
        import io

        text_content = content.decode('utf-8')
        csv_reader = csv.DictReader(io.StringIO(text_content))

        for row in csv_reader:
            try:
                text = row.get('text', '').strip()
                row_label = row.get('label', label).strip()

                if not text or row_label not in ['hateful', 'non_hateful']:
                    error_count += 1
                    continue

                db_data = TrainingData(
                    text=text,
                    label=row_label,
                    label_cn="仇恨内容" if row_label == "hateful" else "正常内容",
                    source="file_upload",
                    language=row.get('language', 'zh'),
                    user_id=user_id,
                )
                db.add(db_data)
                imported_count += 1
            except Exception:
                error_count += 1

    elif file_ext == 'json':
        # 解析JSON文件
        try:
            data = json.loads(content)
            if isinstance(data, list):
                for item in data:
                    try:
                        text = item.get('text', '').strip()
                        item_label = item.get('label', label).strip()

                        if not text or item_label not in ['hateful', 'non_hateful']:
                            error_count += 1
                            continue

                        db_data = TrainingData(
                            text=text,
                            label=item_label,
                            label_cn="仇恨内容" if item_label == "hateful" else "正常内容",
                            source="file_upload",
                            language=item.get('language', 'zh'),
                            user_id=user_id,
                        )
                        db.add(db_data)
                        imported_count += 1
                    except Exception:
                        error_count += 1
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="无效的JSON文件")
    else:
        raise HTTPException(status_code=400, detail="不支持的文件格式，请上传CSV或JSON文件")

    await db.commit()

    return {
        "message": "文件上传处理完成",
        "imported_count": imported_count,
        "error_count": error_count,
        "filename": file.filename,
    }


# === 训练会话管理 ===

@router.post("/sessions", response_model=TrainingSessionResponse)
async def create_training_session(
    session: TrainingSessionCreate,
    db: AsyncSession = Depends(get_db),
    user_id: Optional[int] = None,
):
    """
    创建训练会话
    """
    # 计算训练样本数
    result = await db.execute(
        select(TrainingData).where(TrainingData.is_active == True)
    )
    num_samples = len(result.scalars().all())

    db_session = TrainingSession(
        session_name=session.session_name,
        description=session.description,
        model_type=session.model_type,
        num_epochs=session.num_epochs,
        learning_rate=int(session.learning_rate * 1e5),  # 转换为整数存储
        batch_size=session.batch_size,
        num_samples=num_samples,
        data_source_filter=json.dumps(session.data_filter) if session.data_filter else None,
        user_id=user_id,
    )

    db.add(db_session)
    await db.commit()
    await db.refresh(db_session)

    return db_session


@router.get("/sessions", response_model=List[TrainingSessionResponse])
async def get_training_sessions(
    skip: int = 0,
    limit: int = 50,
    status: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """
    获取训练会话列表
    """
    query = select(TrainingSession)

    if status:
        query = query.where(TrainingSession.status == status)

    query = query.offset(skip).limit(limit).order_by(TrainingSession.created_at.desc())

    result = await db.execute(query)
    return result.scalars().all()


@router.get("/sessions/{session_id}", response_model=TrainingSessionResponse)
async def get_training_session(
    session_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    获取训练会话详情
    """
    result = await db.execute(
        select(TrainingSession).where(TrainingSession.id == session_id)
    )
    session = result.scalar_one_or_none()

    if not session:
        raise HTTPException(status_code=404, detail="训练会话不存在")

    return session


@router.put("/sessions/{session_id}", response_model=TrainingSessionResponse)
async def update_training_session(
    session_id: int,
    update_data: TrainingSessionUpdate,
    db: AsyncSession = Depends(get_db),
):
    """
    更新训练会话
    """
    result = await db.execute(
        select(TrainingSession).where(TrainingSession.id == session_id)
    )
    session = result.scalar_one_or_none()

    if not session:
        raise HTTPException(status_code=404, detail="训练会话不存在")

    # 更新字段
    update_dict = update_data.dict(exclude_unset=True)

    # 特殊处理数值字段
    if "accuracy" in update_dict and update_dict["accuracy"] is not None:
        update_dict["accuracy"] = int(update_dict["accuracy"] * 100)

    if "loss" in update_dict and update_dict["loss"] is not None:
        update_dict["loss"] = int(update_dict["loss"] * 1000)

    for field, value in update_dict.items():
        setattr(session, field, value)

    await db.commit()
    await db.refresh(session)

    return session


@router.post("/sessions/{session_id}/start")
async def start_training_session(
    session_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    开始训练会话（实际训练逻辑需要单独实现）
    """
    result = await db.execute(
        select(TrainingSession).where(TrainingSession.id == session_id)
    )
    session = result.scalar_one_or_none()

    if not session:
        raise HTTPException(status_code=404, detail="训练会话不存在")

    if session.status == "running":
        raise HTTPException(status_code=400, detail="训练会话已在运行中")

    await db.commit()
    result = await training_service.start_training(session_id)
    return {
        "message": "训练会话已启动",
        "session_id": session_id,
        "status": "running",
        "task_id": result.get("task_id"),
    }


@router.get("/sessions/{session_id}/status")
async def get_training_session_status(
    session_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    获取训练进度和实时指标（用于前端轮询）
    """
    result = await db.execute(
        select(TrainingSession).where(TrainingSession.id == session_id)
    )
    session = result.scalar_one_or_none()

    if not session:
        raise HTTPException(status_code=404, detail="训练会话不存在")

    return await training_service.get_training_status(session_id, db)


@router.get("/stats")
async def get_training_stats(db: AsyncSession = Depends(get_db)):
    """
    获取训练数据统计
    """
    # 数据总数
    result = await db.execute(select(TrainingData))
    total_data = len(result.scalars().all())

    # 按标签统计
    result = await db.execute(
        select(TrainingData.label, select(TrainingData).count())
        .where(TrainingData.is_active == True)
        .group_by(TrainingData.label)
    )
    label_stats = result.all()

    # 会话统计
    result = await db.execute(select(TrainingSession))
    total_sessions = len(result.scalars().all())

    result = await db.execute(
        select(TrainingSession.status, select(TrainingSession).count())
        .group_by(TrainingSession.status)
    )
    session_stats = result.all()

    return {
        "data_stats": {
            "total": total_data,
            "by_label": {label: count for label, count in label_stats},
        },
        "session_stats": {
            "total": total_sessions,
            "by_status": {status: count for status, count in session_stats},
        },
    }


# === FS-CMA-MM 高级训练 API ===

@router.get("/config-presets", response_model=AdvancedTrainingConfig)
async def get_config_presets():
    """
    获取默认训练配置预设
    对应PyQt.py中的DEFAULT_CONFIG
    """
    from app.services.model_training_service import model_training_service
    return AdvancedTrainingConfig(**model_training_service.get_default_config())


@router.post("/validate-config", response_model=ConfigValidationResult)
async def validate_training_config(config: AdvancedTrainingConfig):
    """
    验证训练配置的有效性
    """
    from app.services.model_training_service import model_training_service
    return model_training_service.validate_config(config.model_dump())


@router.get("/datasets-info", response_model=DatasetsInfoResponse)
async def get_datasets_info():
    """
    获取支持的数据集信息
    """
    from app.services.model_training_service import model_training_service
    return model_training_service.get_datasets_info()


@router.post("/start-advanced")
async def start_advanced_training(
    request: AdvancedTrainingStart,
    db: AsyncSession = Depends(get_db),
):
    """
    启动FS-CMA-MM高级训练

    使用真实的ViT-BERT双编码器模型进行训练，
    支持跨模态注意力、少样本学习等完整功能。
    """
    from app.services.model_training_service import model_training_service

    # 尝试查找会话，如果不存在则创建
    result = await db.execute(
        select(TrainingSession).where(TrainingSession.id == request.session_id)
    )
    session = result.scalar_one_or_none()

    # 如果会话不存在，创建一个新会话
    if not session:
        session = TrainingSession(
            id=request.session_id,
            session_name=f"训练任务 #{request.session_id}",
            status="pending",
        )
        db.add(session)
        await db.commit()
        await db.refresh(session)

    # 启动训练
    config_dict = request.config.model_dump()
    result = model_training_service.start_training(
        session_id=request.session_id,
        config=config_dict,
    )

    if result["success"]:
        session.status = "running"
        session.started_at = datetime.utcnow()
        await db.commit()

    return result


@router.post("/stop")
async def stop_training(
    db: AsyncSession = Depends(get_db),
):
    """
    停止当前运行的训练任务
    """
    from app.services.model_training_service import model_training_service

    result = model_training_service.stop_training()

    if result["success"]:
        # 更新数据库中的会话状态
        session_id = result.get("session_id")
        if session_id:
            result_db = await db.execute(
                select(TrainingSession).where(TrainingSession.id == session_id)
            )
            session = result_db.scalar_one_or_none()
            if session:
                session.status = "stopped"
                session.completed_at = datetime.utcnow()
                await db.commit()

    return result


@router.get("/status")
async def get_training_status():
    """
    获取当前训练状态

    返回训练进度、日志、最佳准确率等信息
    """
    from app.services.model_training_service import model_training_service
    return model_training_service.get_status()


@router.get("/logs", response_model=TrainingLogsResponse)
async def get_training_logs():
    """
    获取训练日志
    """
    from app.services.model_training_service import model_training_service
    progress = model_training_service.get_progress()
    return {
        "logs": progress.logs,
        "total_count": len(progress.logs),
    }