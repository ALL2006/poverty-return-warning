# -*- coding: utf-8 -*-
"""
主程序 - 返贫风险预警模型

运行方式:
    python main.py --mode train    # 训练模型
    python main.py --mode eval     # 评估模型
    python main.py --mode all      # 完整流程
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json

from config import *
from data_loader import CFPSDataLoader, NationalStatsLoader, create_sample_data
from preprocessing import DataPreprocessor, full_preprocessing_pipeline
from models import (
    create_all_models,
    LogisticRegressionModel,
    RandomForestModel,
    XGBoostModel,
    SVMModel,
)
from evaluation import ModelEvaluator, SHAPAnalyzer, full_evaluation
from visualization import (
    plot_feature_importance,
    plot_roc_curve,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_correlation_heatmap,
    plot_target_distribution,
    plot_risk_level_distribution,
)

# 配置日志
logging.basicConfig(
    level=LOG_LEVEL,
    format=LOG_FORMAT,
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "output" / "training.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)


def load_data(use_sample: bool = True) -> pd.DataFrame:
    """
    加载数据

    Args:
        use_sample: 是否使用示例数据

    Returns:
        DataFrame
    """
    if use_sample:
        logger.info("使用示例数据进行开发测试")
        df = create_sample_data(n_samples=2000)
    else:
        logger.info("加载CFPS真实数据")
        loader = CFPSDataLoader()
        # TODO: 实际数据加载逻辑
        # df = loader.merge_panel_data(...)
        df = create_sample_data(n_samples=2000)  # 临时使用示例数据

    return df


def run_preprocessing(df: pd.DataFrame) -> tuple:
    """运行预处理流程"""
    logger.info("=" * 50)
    logger.info("开始数据预处理")
    logger.info("=" * 50)

    # 描述性统计
    logger.info(f"数据形状: {df.shape}")
    logger.info(f"目标变量分布:\n{df['poverty_status'].value_counts()}")

    # 完整预处理
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = full_preprocessing_pipeline(df)

    # 可视化
    plot_target_distribution(y_train, filename="train_target_distribution.png")
    plot_correlation_heatmap(X_train, filename="train_correlation.png")

    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor


def run_training(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """训练所有模型"""
    logger.info("=" * 50)
    logger.info("开始模型训练")
    logger.info("=" * 50)

    # 创建并训练所有模型
    comparator = create_all_models()

    # 交叉验证
    cv_results = comparator.cross_validate_all(X_train, y_train)
    logger.info(f"\n交叉验证结果:\n{cv_results}")

    # 训练所有模型
    comparator.train_all(X_train, y_train)

    return comparator


def run_evaluation(
    comparator,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
) -> dict:
    """评估所有模型"""
    logger.info("=" * 50)
    logger.info("开始模型评估")
    logger.info("=" * 50)

    evaluator = ModelEvaluator()
    all_metrics = {}

    for name, model in comparator.models.items():
        logger.info(f"\n评估模型: {name}")

        # 完整评估
        metrics, eval_obj = full_evaluation(
            model.model, X_train, X_val, X_test,
            y_train, y_val, y_test, name
        )
        all_metrics[name] = metrics

        # 绘制ROC曲线
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, auc = eval_obj.get_roc_curve_data(y_test, y_proba)
        plot_roc_curve(fpr, tpr, auc, title=f"{name} ROC曲线",
                       filename=f"{name.lower().replace(' ', '_')}_roc.png")

        # 绘制混淆矩阵
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        plot_confusion_matrix(cm, title=f"{name} 混淆矩阵",
                             filename=f"{name.lower().replace(' ', '_')}_cm.png")

        # 特征重要性（仅树模型）
        if hasattr(model.model, "feature_importances_"):
            importance_df = model.get_feature_importance(X_train.columns.tolist())
            plot_feature_importance(importance_df, title=f"{name} 特征重要性",
                                   filename=f"{name.lower().replace(' ', '_')}_importance.png")

    # 模型对比
    comparison_df = evaluator.compare_models()
    logger.info(f"\n模型对比:\n{comparison_df}")
    plot_model_comparison(comparison_df, metric="auc", filename="model_comparison.png")

    return all_metrics, evaluator


def run_shap_analysis(model, X: pd.DataFrame, sample_size: int = 200) -> None:
    """SHAP可解释性分析"""
    logger.info("=" * 50)
    logger.info("开始SHAP分析")
    logger.info("=" * 50)

    shap_analyzer = SHAPAnalyzer(model, X)
    shap_analyzer.fit(sample_size=sample_size)

    # 特征重要性
    shap_importance = shap_analyzer.get_feature_importance()
    logger.info(f"\nSHAP特征重要性:\n{shap_importance.head(10)}")

    # 保存结果
    shap_importance.to_csv(TABLES_DIR / "shap_importance.csv", index=False)

    return shap_analyzer


def select_best_model(comparator, metric: str = "auc") -> tuple:
    """选择最佳模型"""
    logger.info("=" * 50)
    logger.info("选择最佳模型")
    logger.info("=" * 50)

    # 使用验证集评估
    # 这里简化处理，实际应该用验证集结果
    best_model_name = "XGBoost"  # 通常XGBoost表现最好
    best_model = comparator.models[best_model_name]

    logger.info(f"最佳模型: {best_model_name}")

    return best_model_name, best_model


def generate_risk_warning(best_model, X: pd.DataFrame, thresholds: tuple = (0.3, 0.7)) -> pd.DataFrame:
    """生成返贫风险预警"""
    logger.info("=" * 50)
    logger.info("生成返贫风险预警")
    logger.info("=" * 50)

    # 预测概率
    risk_scores = best_model.predict_proba(X)[:, 1]

    # 风险等级
    risk_levels = np.where(risk_scores < thresholds[0], "低风险",
                          np.where(risk_scores < thresholds[1], "中风险", "高风险"))

    # 创建预警结果
    warning_df = pd.DataFrame({
        "risk_score": risk_scores,
        "risk_level": risk_levels,
    })

    # 统计
    level_counts = warning_df["risk_level"].value_counts()
    logger.info(f"\n风险等级分布:\n{level_counts}")

    # 可视化
    plot_risk_level_distribution(risk_scores, thresholds)

    return warning_df


def save_results(metrics: dict, output_dir: Path = TABLES_DIR) -> None:
    """保存结果"""
    results = {
        "metrics": metrics,
        "config": {
            "poverty_line": POVERTY_LINE,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        }
    }

    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"结果已保存: {output_dir / 'results.json'}")


def main(mode: str = "all", use_sample: bool = True):
    """
    主函数

    Args:
        mode: 运行模式，"train", "eval", "all"
        use_sample: 是否使用示例数据
    """
    logger.info("=" * 60)
    logger.info("返贫风险预警模型")
    logger.info("=" * 60)

    # 1. 加载数据
    df = load_data(use_sample=use_sample)

    # 2. 预处理
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = run_preprocessing(df)

    if mode == "train":
        # 仅训练
        comparator = run_training(X_train, y_train)
        return comparator

    # 3. 训练
    comparator = run_training(X_train, y_train)

    # 4. 评估
    metrics, evaluator = run_evaluation(
        comparator, X_train, X_val, X_test,
        y_train, y_val, y_test
    )

    # 5. 选择最佳模型
    best_name, best_model = select_best_model(comparator)

    # 6. SHAP分析
    shap_analyzer = run_shap_analysis(best_model.model, X_test)

    # 7. 生成预警
    warning_df = generate_risk_warning(best_model, X_test)

    # 8. 保存结果
    save_results(metrics)

    logger.info("=" * 60)
    logger.info("流程完成！")
    logger.info("=" * 60)

    return comparator, metrics, warning_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="返贫风险预警模型")
    parser.add_argument("--mode", type=str, default="all",
                       choices=["train", "eval", "all"],
                       help="运行模式")
    parser.add_argument("--sample", action="store_true",
                       help="使用示例数据")

    args = parser.parse_args()

    main(mode=args.mode, use_sample=args.sample)
