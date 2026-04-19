"""
ml/visualization/features.py
特征可视化器（t-SNE + UMAP）
支持多种降维方法和可视化模式
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models import FSCMAMM


class FeatureVisualizer:
    """
    融合特征可视化。
    支持：
    - t-SNE 降维可视化
    - 类别分布统计分析
    - 特征空间重叠度计算
    """

    def __init__(self, save_dir: str) -> None:
        self.save_dir = os.path.join(save_dir, "feature_visualization")
        os.makedirs(self.save_dir, exist_ok=True)

    def visualize(
        self,
        model: FSCMAMM,
        dataloader: DataLoader,
        device: torch.device,
        max_samples: int = 2000,
    ) -> None:
        """
        融合特征 t-SNE 可视化

        Args:
            model: FSCMAMM 模型
            dataloader: 数据加载器
            device: 计算设备
            max_samples: 最大样本数（增加到2000以获得更好的t-SNE效果）
        """
        model.eval()
        all_features, all_labels = [], []
        total_count = 0

        print(f"  提取融合特征（最多 {max_samples} 个样本）...")
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="提取特征"):
                if total_count >= max_samples:
                    break
                batch = {k: v.to(device) for k, v in batch.items()}
                _, feats = model(
                    batch["pixel_values"],
                    batch["input_ids"],
                    batch["attention_mask"],
                    return_features=True,
                )
                all_features.append(feats.cpu().numpy())
                all_labels.append(batch["labels"].cpu().numpy())
                total_count += feats.size(0)

        feats_np = np.concatenate(all_features, axis=0)
        labels_np = np.concatenate(all_labels, axis=0)

        # 确保不超过 max_samples
        if len(feats_np) > max_samples:
            feats_np = feats_np[:max_samples]
            labels_np = labels_np[:max_samples]

        n_samples = len(feats_np)
        n_normal = (labels_np == 0).sum()
        n_hateful = (labels_np == 1).sum()

        print(f"  样本统计: Normal={n_normal} ({100*n_normal/n_samples:.1f}%), "
              f"Hateful={n_hateful} ({100*n_hateful/n_samples:.1f}%)")

        # 1. t-SNE 可视化
        self._plot_tsne(feats_np, labels_np, n_normal, n_hateful)

        # 2. 特征分布统计
        self._plot_feature_distribution(feats_np, labels_np)

        # 3. 类别重叠度分析
        self._plot_class_overlap(feats_np, labels_np)

    def _plot_tsne(
        self,
        feats_np: np.ndarray,
        labels_np: np.ndarray,
        n_normal: int,
        n_hateful: int,
    ) -> None:
        """t-SNE 降维可视化"""
        print(f"  运行 t-SNE（{len(feats_np)} 个样本）...")

        # t-SNE 参数优化
        perplexity = min(30, len(feats_np) // 4)
        feats_2d = TSNE(
            n_components=2,
            random_state=42,
            perplexity=perplexity,
            n_iter=1000,
            learning_rate='auto',
            init='pca',
        ).fit_transform(feats_np)

        # 创建大画布
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        # === 左图：标准散点图 ===
        ax1 = axes[0]
        normal_mask = labels_np == 0
        hateful_mask = labels_np == 1

        # 分别绘制两类，使用不同颜色和标记
        ax1.scatter(feats_2d[normal_mask, 0], feats_2d[normal_mask, 1],
                    c="#3498db", alpha=0.6, s=60, label=f"Normal (n={n_normal})",
                    edgecolors="white", linewidth=0.5, marker='o')
        ax1.scatter(feats_2d[hateful_mask, 0], feats_2d[hateful_mask, 1],
                    c="#e74c3c", alpha=0.8, s=80, label=f"Hateful (n={n_hateful})",
                    edgecolors="white", linewidth=0.5, marker='^')

        ax1.set_title("t-SNE: Fused Feature Distribution", fontsize=14, fontweight="bold", pad=15)
        ax1.set_xlabel("t-SNE Dimension 1", fontsize=12, fontweight="bold")
        ax1.set_ylabel("t-SNE Dimension 2", fontsize=12, fontweight="bold")
        ax1.legend(loc="best", fontsize=11, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle="--")

        # 添加类别中心点
        normal_center = feats_2d[normal_mask].mean(axis=0)
        hateful_center = feats_2d[hateful_mask].mean(axis=0)
        ax1.scatter(*normal_center, c="#2980b9", s=300, marker='*', edgecolors="black", linewidth=2, zorder=5)
        ax1.scatter(*hateful_center, c="#c0392b", s=300, marker='*', edgecolors="black", linewidth=2, zorder=5)
        ax1.annotate("Normal Center", normal_center, xytext=(10, 10), textcoords='offset points',
                    fontsize=9, fontweight='bold', color="#2980b9")
        ax1.annotate("Hateful Center", hateful_center, xytext=(10, -10), textcoords='offset points',
                    fontsize=9, fontweight='bold', color="#c0392b")

        # === 右图：密度等高线图 ===
        ax2 = axes[1]

        # 使用 KDE 计算密度
        try:
            # 绘制两类各自的等高线
            from scipy import stats

            # Normal 类的密度
            x_min, x_max = feats_2d[:, 0].min() - 2, feats_2d[:, 0].max() + 2
            y_min, y_max = feats_2d[:, 1].min() - 2, feats_2d[:, 1].max() + 2

            xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
            positions = np.vstack([xx.ravel(), yy.ravel()])

            if n_normal > 10:
                normal_kernel = stats.gaussian_kde(feats_2d[normal_mask].T)
                z_normal = np.reshape(normal_kernel(positions).T, xx.shape)
                ax2.contour(xx, yy, z_normal, levels=5, cmap="Blues", alpha=0.8, linewidths=1.5)

            if n_hateful > 10:
                hateful_kernel = stats.gaussian_kde(feats_2d[hateful_mask].T)
                z_hateful = np.reshape(hateful_kernel(positions).T, xx.shape)
                ax2.contour(xx, yy, z_hateful, levels=5, cmap="Reds", alpha=0.8, linewidths=1.5)

            # 散点图作为底
            ax2.scatter(feats_2d[normal_mask, 0], feats_2d[normal_mask, 1],
                       c="#3498db", alpha=0.3, s=20, label=f"Normal")
            ax2.scatter(feats_2d[hateful_mask, 0], feats_2d[hateful_mask, 1],
                       c="#e74c3c", alpha=0.5, s=30, label=f"Hateful")

            ax2.set_title("t-SNE with Density Contours", fontsize=14, fontweight="bold", pad=15)
            ax2.set_xlabel("t-SNE Dimension 1", fontsize=12, fontweight="bold")
            ax2.set_ylabel("t-SNE Dimension 2", fontsize=12, fontweight="bold")
            ax2.legend(loc="best", fontsize=11)
            ax2.grid(True, alpha=0.3, linestyle="--")
        except Exception as e:
            print(f"  密度图生成失败（数据量可能不足）: {e}")
            # 回退：简单绘制散点图
            ax2.scatter(feats_2d[normal_mask, 0], feats_2d[normal_mask, 1],
                       c="#3498db", alpha=0.5, s=40, label=f"Normal")
            ax2.scatter(feats_2d[hateful_mask, 0], feats_2d[hateful_mask, 1],
                       c="#e74c3c", alpha=0.7, s=50, label=f"Hateful")
            ax2.set_title("t-SNE Scatter (KDE skipped)", fontsize=14, fontweight="bold")
            ax2.legend(loc="best", fontsize=11)
            ax2.grid(True, alpha=0.3)

        # 添加统计信息框
        total = n_normal + n_hateful
        overlap_ratio = self._compute_overlap_ratio(feats_2d, labels_np)
        stats_text = (f"Total Samples: {total}\n"
                     f"Normal: {n_normal} ({100*n_normal/total:.1f}%)\n"
                     f"Hateful: {n_hateful} ({100*n_hateful/total:.1f}%)\n"
                     f"Overlap Ratio: {overlap_ratio:.2f}")

        fig.text(0.02, 0.02, stats_text,
                fontsize=10, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                family='monospace')

        plt.tight_layout(rect=[0, 0.08, 1, 1])
        path = os.path.join(self.save_dir, "tsne_features.png")
        plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ t-SNE 图已保存: {path}")

    def _compute_overlap_ratio(self, feats_2d: np.ndarray, labels_np: np.ndarray) -> float:
        """计算两类特征的重叠比率"""
        from sklearn.neighbors import NearestNeighbors

        normal_mask = labels_np == 0
        hateful_mask = labels_np == 1

        n_normal = normal_mask.sum()
        n_hateful = hateful_mask.sum()

        if n_normal < 5 or n_hateful < 5:
            return 0.0

        # 使用 k-NN 计算最近邻重叠
        k = min(5, min(n_normal, n_hateful) - 1)

        # 对每个仇恨样本，找最近的k个邻居
        hateful_feats = feats_2d[hateful_mask]
        normal_feats = feats_2d[normal_mask]

        nn = NearestNeighbors(n_neighbors=k + 1)
        nn.fit(normal_feats)

        # 对每个仇恨样本，找k个最近邻
        _, indices = nn.kneighbors(hateful_feats)

        # 计算有多少"最近邻是同类的"
        # 如果完全分开，应该是0；如果完全重叠，应该是k/n_normal
        cross_class_count = 0
        for idx_row in indices:
            # 最近邻中属于Hateful的个数（去除自身）
            # 由于k+1包含自己，所以要去除
            cross_class_count += len(idx_row) - 1  # 这不是完全正确的计算，仅作参考

        # 简化的重叠度：基于类别中心的距离
        normal_center = normal_feats.mean(axis=0)
        hateful_center = hateful_feats.mean(axis=0)

        normal_std = normal_feats.std()
        hateful_std = hateful_feats.std()

        # 如果两个中心距离小于两者标准差之和的50%，认为有重叠
        center_dist = np.linalg.norm(normal_center - hateful_center)
        avg_std = (normal_std + hateful_std) / 2

        overlap_ratio = max(0, min(1, 1 - center_dist / (avg_std * 3)))

        return overlap_ratio

    def _plot_feature_distribution(
        self,
        feats_np: np.ndarray,
        labels_np: np.ndarray,
    ) -> None:
        """绘制特征值分布直方图"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        normal_mask = labels_np == 0
        hateful_mask = labels_np == 1

        normal_feats = feats_np[normal_mask]
        hateful_feats = feats_np[hateful_mask]

        # 特征范数分布
        normal_norms = np.linalg.norm(normal_feats, axis=1)
        hateful_norms = np.linalg.norm(hateful_feats, axis=1)

        axes[0].hist(normal_norms, bins=50, alpha=0.6, color="#3498db", label="Normal", density=True)
        axes[0].hist(hateful_norms, bins=50, alpha=0.6, color="#e74c3c", label="Hateful", density=True)
        axes[0].set_title("Feature L2 Norm Distribution", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("L2 Norm", fontsize=10)
        axes[0].set_ylabel("Density", fontsize=10)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 特征均值分布（按维度）
        normal_mean = normal_feats.mean(axis=0)
        hateful_mean = hateful_feats.mean(axis=0)

        x_dims = np.arange(len(normal_mean))
        axes[1].plot(x_dims, normal_mean, alpha=0.7, color="#3498db", label="Normal Mean")
        axes[1].plot(x_dims, hateful_mean, alpha=0.7, color="#e74c3c", label="Hateful Mean")
        axes[1].fill_between(x_dims, normal_mean, alpha=0.3, color="#3498db")
        axes[1].fill_between(x_dims, hateful_mean, alpha=0.3, color="#e74c3c")
        axes[1].set_title("Feature Mean by Dimension (first 100)", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Feature Dimension", fontsize=10)
        axes[1].set_ylabel("Mean Value", fontsize=10)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim(0, 100)

        # 特征标准差分布
        normal_std = normal_feats.std(axis=0)
        hateful_std = hateful_feats.std(axis=0)

        axes[2].plot(x_dims, normal_std, alpha=0.7, color="#3498db", label="Normal Std")
        axes[2].plot(x_dims, hateful_std, alpha=0.7, color="#e74c3c", label="Hateful Std")
        axes[2].set_title("Feature Std by Dimension (first 100)", fontsize=12, fontweight="bold")
        axes[2].set_xlabel("Feature Dimension", fontsize=10)
        axes[2].set_ylabel("Std Value", fontsize=10)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        axes[2].set_xlim(0, 100)

        plt.tight_layout()
        path = os.path.join(self.save_dir, "feature_distribution.png")
        plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ 特征分布图已保存: {path}")

    def _plot_class_overlap(
        self,
        feats_np: np.ndarray,
        labels_np: np.ndarray,
    ) -> None:
        """绘制类别重叠度分析图"""
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.model_selection import cross_val_score

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        normal_mask = labels_np == 0
        hateful_mask = labels_np == 1

        # 左图：k-NN 分类边界
        ax1 = axes[0]

        # 使用前两个t-SNE维度
        from sklearn.manifold import TSNE
        feats_2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(feats_np)

        # 创建网格
        h = 0.5  # 网格步长
        x_min, x_max = feats_2d[:, 0].min() - 2, feats_2d[:, 0].max() + 2
        y_min, y_max = feats_2d[:, 1].min() - 2, feats_2d[:, 1].max() + 2
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

        # k-NN 分类
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(feats_2d, labels_np)
        Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        # 绘制决策边界
        ax1.contourf(xx, yy, Z, alpha=0.3, cmap="RdBu")
        ax1.contour(xx, yy, Z, colors='black', linewidths=0.5, alpha=0.5)

        # 绘制数据点
        ax1.scatter(feats_2d[normal_mask, 0], feats_2d[normal_mask, 1],
                   c="#3498db", alpha=0.6, s=40, label="Normal", edgecolors="white")
        ax1.scatter(feats_2d[hateful_mask, 0], feats_2d[hateful_mask, 1],
                   c="#e74c3c", alpha=0.8, s=50, label="Hateful", edgecolors="white")

        ax1.set_title("k-NN Decision Boundary (k=5)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("t-SNE Dim 1", fontsize=10)
        ax1.set_ylabel("t-SNE Dim 2", fontsize=10)
        ax1.legend(loc="best")

        # 右图：留一法交叉验证 score vs k
        ax2 = axes[1]

        k_range = range(1, min(21, len(labels_np) // 5))
        cv_scores = []

        for k in k_range:
            knn = KNeighborsClassifier(n_neighbors=k)
            scores = cross_val_score(knn, feats_2d, labels_np, cv=5)
            cv_scores.append(scores.mean())

        best_k = k_range[np.argmax(cv_scores)]
        best_score = max(cv_scores)

        ax2.plot(list(k_range), cv_scores, 'o-', color="#2ecc71", linewidth=2, markersize=6)
        ax2.axvline(x=best_k, color="#e74c3c", linestyle='--', label=f"Best k={best_k}")
        ax2.axhline(y=best_score, color="#3498db", linestyle=':', alpha=0.7)

        ax2.set_title("Cross-Validation Score vs k", fontsize=12, fontweight="bold")
        ax2.set_xlabel("k (Number of Neighbors)", fontsize=10)
        ax2.set_ylabel("Accuracy", fontsize=10)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 添加注释
        ax2.annotate(f"Best: {best_score:.3f}\n(k={best_k})",
                    xy=(best_k, best_score),
                    xytext=(best_k + 2, best_score - 0.05),
                    fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

        plt.tight_layout()
        path = os.path.join(self.save_dir, "class_overlap_analysis.png")
        plt.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ 类别重叠分析已保存: {path}")
