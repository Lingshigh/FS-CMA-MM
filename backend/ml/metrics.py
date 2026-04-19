"""
ml/metrics.py
评估指标工具类 - 提供 Precision/Recall/F1、混淆矩阵、置信区间等计算功能
"""
from __future__ import annotations

import numpy as np
import scipy.stats as stats
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    accuracy_score,
)


def compute_precision_recall_f1(
    predictions: list | np.ndarray,
    labels: list | np.ndarray,
    average: str = "binary",
    pos_label: int = 1,
) -> dict:
    """
    Args:
        predictions: 预测标签列表或数组
        labels: 真实标签列表或数组
        average: sklearn.metrics.precision_score 的 average 参数
        pos_label: 正类标签（用于 binary 分类）
    Returns:
        包含 precision、recall、f1 的字典
    """
    predictions = np.array(predictions)
    labels = np.array(labels)

    precision = precision_score(labels, predictions, average=average, pos_label=pos_label, zero_division=0)
    recall = recall_score(labels, predictions, average=average, pos_label=pos_label, zero_division=0)
    f1 = f1_score(labels, predictions, average=average, pos_label=pos_label, zero_division=0)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compute_confusion_matrix(
    predictions: list | np.ndarray,
    labels: list | np.ndarray,
) -> np.ndarray:
    """
    Args:
        predictions: 预测标签列表或数组
        labels: 真实标签列表或数组
    Returns:
        形状为 (n_classes, n_classes) 的混淆矩阵
    """
    predictions = np.array(predictions)
    labels = np.array(labels)
    return confusion_matrix(labels, predictions)


def compute_accuracy(
    predictions: list | np.ndarray,
    labels: list | np.ndarray,
) -> float:
    """
    Args:
        predictions: 预测标签列表或数组
        labels: 真实标签列表或数组

    Returns:
        准确率 (0-100)
    """
    predictions = np.array(predictions)
    labels = np.array(labels)
    return float(accuracy_score(labels, predictions) * 100)


def compute_confidence_interval(
    values: list | np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float, tuple[float, float]]:
    """
    Args:
        values: 样本值列表或数组
        confidence: 置信水平，默认 0.95 (95%)
    Returns:
        (mean, std, (ci_lower, ci_upper)) 元组
    """
    values = np.array(values)
    n = len(values)

    if n < 2:
        # 样本数不足时返回简单估计
        mean = float(np.mean(values))
        return mean, 0.0, (mean, mean)

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))  # 样本标准差

    # t 分布临界值
    t = stats.t.ppf((1 + confidence) / 2, n - 1)
    margin = t * std / np.sqrt(n)

    ci_lower = mean - margin
    ci_upper = mean + margin

    return mean, std, (ci_lower, ci_upper)


def compute_all_metrics(
    predictions: list | np.ndarray,
    labels: list | np.ndarray,
    confidence: float = 0.95,
) -> dict:
    """
    计算所有评估指标（准确率、精确率、召回率、F1、混淆矩阵）。

    Args:
        predictions: 预测标签列表或数组
        labels: 真实标签列表或数组
        confidence: 置信区间置信水平

    Returns:
        包含所有指标的字典
    """
    # 转换为 numpy 数组
    predictions = np.array(predictions)
    labels = np.array(labels)

    # 计算各项指标
    accuracy = compute_accuracy(predictions, labels)
    prf = compute_precision_recall_f1(predictions, labels)
    cm = compute_confusion_matrix(predictions, labels)

    return {
        "accuracy": accuracy,
        "precision": prf["precision"],
        "recall": prf["recall"],
        "f1": prf["f1"],
        "confusion_matrix": cm.tolist(),
    }


def format_metrics_table(
    results: list[dict],
    metric_names: list[str] = None,
    title: str = "Metrics Comparison",
) -> str:
    """
    格式化指标结果为表格字符串（用于打印）。

    Args:
        results: 结果字典列表，每个字典包含 name 和 metrics
        metric_names: 要显示的指标名称列表
        title: 表格标题

    Returns:
        格式化的表格字符串
    """
    if metric_names is None:
        metric_names = ["accuracy", "precision", "recall", "f1"]

    # 表头
    header = f"{'Model':<25}"
    for m in metric_names:
        header += f" {m.upper():>12}"
    header += f" {'95% CI':<20}"

    # 分隔线
    separator = "-" * len(header)

    lines = [
        "",
        title,
        separator,
        header,
        separator,
    ]

    # 数据行
    for result in results:
        name = result.get("name", "Unknown")
        metrics = result.get("metrics", {})

        row = f"{name:<25}"
        for m in metric_names:
            if m in metrics:
                if isinstance(metrics[m], dict) and "mean" in metrics[m]:
                    # 包含统计信息的格式
                    val = metrics[m]["mean"]
                    std = metrics[m].get("std", 0)
                    row += f" {val:>10.2f}±{std:.2f}"
                else:
                    row += f" {metrics[m]:>12.2f}"
            else:
                row += f" {'N/A':>12}"
        lines.append(row)

    lines.append(separator)

    return "\n".join(lines)


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: str = None,
    class_names: list[str] = None,
    figsize: tuple = (8, 6),
    dpi: int = 300,
) -> None:
    """
    绘制并保存混淆矩阵热图。

    Args:
        cm: 混淆矩阵
        title: 图表标题
        save_path: 保存路径（可选）
        class_names: 类别名称列表
        figsize: 图像尺寸
        dpi: 图像分辨率
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    if class_names is None:
        class_names = ["Normal", "Hateful"]

    fig, ax = plt.subplots(figsize=figsize)

    # 使用 YlOrBr 色图，比 Blues 有更好的对比度
    # annot=True 显示数值，fmt="d" 整数格式，linewidths=0.5 添加网格线
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrBr",
        ax=ax,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count", "shrink": 0.8},
        linewidths=2,
        linecolor="white",
        annot_kws={"size": 14, "weight": "bold"},
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold", labelpad=10)

    # 设置tick labels样式
    ax.tick_params(axis="both", labelsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close()
    else:
        plt.show()


def aggregate_multi_seed_results(
    results_per_seed: list[dict],
    confidence: float = 0.95,
) -> dict:
    """
    汇总多个随机种子的运行结果，计算均值、标准差和置信区间。

    Args:
        results_per_seed: 每个种子的结果列表，每个元素包含 accuracy, precision, recall, f1 等
        confidence: 置信水平

    Returns:
        汇总结果，包含每个指标的 mean, std, ci_95, runs
    """
    metrics = ["accuracy", "precision", "recall", "f1"]
    aggregated = {}

    for metric in metrics:
        values = [r[metric] for r in results_per_seed if metric in r]
        if not values:
            continue

        mean, std, ci = compute_confidence_interval(values, confidence)

        aggregated[metric] = {
            "mean": mean,
            "std": std,
            "ci_95": list(ci),
            "runs": values,
        }

    return aggregated
