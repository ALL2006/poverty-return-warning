# -*- coding: utf-8 -*-
"""
可视化模块 - 返贫风险预警模型
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging

from config import FIGURES_DIR, FONT_FAMILY, FIGURE_SIZE, COLORS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams["font.sans-serif"] = [FONT_FAMILY, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def save_figure(fig: plt.Figure, filename: str, dpi: int = 300) -> None:
    """保存图表"""
    save_path = FIGURES_DIR / filename
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    logger.info(f"图表已保存: {save_path}")
    plt.close(fig)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    title: str = "特征重要性",
    top_n: int = 15,
    filename: str = "feature_importance.png",
) -> plt.Figure:
    """
    绘制特征重要性图

    Args:
        importance_df: 包含feature和importance列的DataFrame
        title: 图表标题
        top_n: 显示前N个特征
        filename: 保存文件名

    Returns:
        Figure对象
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # 取前N个特征
    plot_df = importance_df.head(top_n).sort_values("importance")

    # 水平条形图
    bars = ax.barh(
        plot_df["feature"],
        plot_df["importance"],
        color=COLORS["primary"],
    )

    ax.set_xlabel("重要性", fontsize=12)
    ax.set_ylabel("特征", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # 添加数值标签
    for bar, value in zip(bars, plot_df["importance"]):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f"{value:.4f}",
                va="center", ha="left", fontsize=9)

    plt.tight_layout()
    save_figure(fig, filename)

    return fig


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    title: str = "ROC曲线",
    filename: str = "roc_curve.png",
) -> plt.Figure:
    """
    绘制ROC曲线

    Args:
        fpr: 假阳性率
        tpr: 真阳性率
        auc: AUC值
        title: 图表标题
        filename: 保存文件名

    Returns:
        Figure对象
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(fpr, tpr, color=COLORS["primary"], lw=2, label=f"ROC曲线 (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="随机猜测")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("假阳性率 (1-特异性)", fontsize=12)
    ax.set_ylabel("真阳性率 (敏感性)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, filename)

    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str] = None,
    title: str = "混淆矩阵",
    filename: str = "confusion_matrix.png",
) -> plt.Figure:
    """
    绘制混淆矩阵

    Args:
        cm: 混淆矩阵
        labels: 类别标签
        title: 图表标题
        filename: 保存文件名

    Returns:
        Figure对象
    """
    if labels is None:
        labels = ["未返贫", "返贫"]

    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制热力图
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )

    ax.set_xlabel("预测标签", fontsize=12)
    ax.set_ylabel("真实标签", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()
    save_figure(fig, filename)

    return fig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metric: str = "auc",
    title: str = "模型对比",
    filename: str = "model_comparison.png",
) -> plt.Figure:
    """
    绘制模型对比图

    Args:
        comparison_df: 模型对比DataFrame
        metric: 对比指标
        title: 图表标题
        filename: 保存文件名

    Returns:
        Figure对象
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    models = comparison_df.index.tolist()
    values = comparison_df[metric].values

    bars = ax.bar(models, values, color=[COLORS["primary"], COLORS["secondary"],
                                          COLORS["success"], COLORS["warning"]])

    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim([0, 1])

    # 添加数值标签
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01,
                f"{value:.4f}", ha="center", fontsize=10)

    plt.xticks(rotation=15)
    plt.tight_layout()
    save_figure(fig, filename)

    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    title: str = "特征相关性热力图",
    filename: str = "correlation_heatmap.png",
) -> plt.Figure:
    """
    绘制相关性热力图

    Args:
        df: 特征DataFrame
        title: 图表标题
        filename: 保存文件名

    Returns:
        Figure对象
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        ax=ax,
    )

    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()
    save_figure(fig, filename)

    return fig


def plot_target_distribution(
    y: pd.Series,
    title: str = "目标变量分布",
    filename: str = "target_distribution.png",
) -> plt.Figure:
    """
    绘制目标变量分布

    Args:
        y: 目标变量
        title: 图表标题
        filename: 保存文件名

    Returns:
        Figure对象
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    value_counts = y.value_counts()
    labels = ["未返贫", "返贫"] if len(value_counts) == 2 else value_counts.index.astype(str)

    colors = [COLORS["success"], COLORS["danger"]][:len(value_counts)]

    ax.pie(
        value_counts,
        labels=labels,
        autopct="%1.1f%%",
        colors=colors,
        explode=[0.05] * len(value_counts),
        startangle=90,
    )

    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()
    save_figure(fig, filename)

    return fig


def plot_shap_summary(
    shap_values: np.ndarray,
    features: pd.DataFrame,
    title: str = "SHAP特征重要性",
    filename: str = "shap_summary.png",
) -> plt.Figure:
    """
    绘制SHAP摘要图

    Args:
        shap_values: SHAP值
        features: 特征数据
        title: 图表标题
        filename: 保存文件名

    Returns:
        Figure对象
    """
    try:
        import shap

        fig, ax = plt.subplots(figsize=(10, 8))

        shap.summary_plot(shap_values, features, show=False, plot_size=None)
        ax.set_title(title, fontsize=14, fontweight="bold")

        plt.tight_layout()
        save_figure(fig, filename)

        return fig
    except ImportError:
        logger.error("请安装shap库: pip install shap")
        return None


def plot_risk_level_distribution(
    risk_scores: np.ndarray,
    thresholds: Tuple[float, float] = (0.3, 0.7),
    title: str = "返贫风险等级分布",
    filename: str = "risk_level_distribution.png",
) -> plt.Figure:
    """
    绘制风险等级分布图

    Args:
        risk_scores: 风险评分
        thresholds: 风险等级阈值 (低/中, 中/高)
        title: 图表标题
        filename: 保存文件名

    Returns:
        Figure对象
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # 划分风险等级
    low_mask = risk_scores < thresholds[0]
    medium_mask = (risk_scores >= thresholds[0]) & (risk_scores < thresholds[1])
    high_mask = risk_scores >= thresholds[1]

    levels = ["低风险", "中风险", "高风险"]
    counts = [low_mask.sum(), medium_mask.sum(), high_mask.sum()]
    colors = [COLORS["success"], COLORS["warning"], COLORS["danger"]]

    bars = ax.bar(levels, counts, color=colors)

    ax.set_xlabel("风险等级", fontsize=12)
    ax.set_ylabel("样本数量", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # 添加数值标签
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(count), ha="center", fontsize=10)

    plt.tight_layout()
    save_figure(fig, filename)

    return fig


if __name__ == "__main__":
    # 测试
    from data_loader import create_sample_data
    from preprocessing import full_preprocessing_pipeline
    from models import RandomForestModel

    df = create_sample_data(500)
    X_train, X_val, X_test, y_train, y_val, y_test, _ = full_preprocessing_pipeline(df)

    # 训练模型
    model = RandomForestModel()
    model.fit(X_train, y_train)

    # 特征重要性
    importance_df = model.get_feature_importance(X_train.columns.tolist())
    plot_feature_importance(importance_df)

    # 目标分布
    plot_target_distribution(y_train)

    # 相关性
    plot_correlation_heatmap(X_train)

    print("可视化测试完成")
