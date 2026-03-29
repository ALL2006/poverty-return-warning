# -*- coding: utf-8 -*-
"""
模型评估模块 - 返贫风险预警模型
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
)
from typing import Dict, Tuple, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """模型评估器"""

    def __init__(self):
        self.metrics: Dict[str, Dict] = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray = None,
        model_name: str = "model",
    ) -> Dict[str, float]:
        """
        计算评估指标

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率（正类）
            model_name: 模型名称

        Returns:
            指标字典
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
        }

        if y_proba is not None:
            metrics["auc"] = roc_auc_score(y_true, y_proba)

        self.metrics[model_name] = metrics

        logger.info(f"{model_name} 评估结果:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")

        return metrics

    def get_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> pd.DataFrame:
        """获取混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(
            cm,
            index=["实际未返贫", "实际返贫"],
            columns=["预测未返贫", "预测返贫"],
        )
        return cm_df

    def get_classification_report(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> str:
        """获取分类报告"""
        return classification_report(y_true, y_pred, target_names=["未返贫", "返贫"])

    def get_roc_curve_data(
        self, y_true: np.ndarray, y_proba: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """获取ROC曲线数据"""
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        return fpr, tpr, auc

    def get_pr_curve_data(
        self, y_true: np.ndarray, y_proba: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """获取PR曲线数据"""
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        return precision, recall

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        metric: str = "f1",
    ) -> Tuple[float, float]:
        """
        寻找最优阈值

        Args:
            y_true: 真实标签
            y_proba: 预测概率
            metric: 优化目标，"f1", "recall", "precision"

        Returns:
            最优阈值和对应的指标值
        """
        thresholds = np.arange(0.1, 0.9, 0.01)
        best_threshold = 0.5
        best_score = 0

        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)

            if metric == "f1":
                score = f1_score(y_true, y_pred, zero_division=0)
            elif metric == "recall":
                score = recall_score(y_true, y_pred, zero_division=0)
            elif metric == "precision":
                score = precision_score(y_true, y_pred, zero_division=0)
            else:
                raise ValueError(f"不支持的指标: {metric}")

            if score > best_score:
                best_score = score
                best_threshold = threshold

        logger.info(f"最优阈值: {best_threshold:.2f}, {metric}: {best_score:.4f}")
        return best_threshold, best_score

    def compare_models(self) -> pd.DataFrame:
        """比较所有模型"""
        if not self.metrics:
            logger.warning("没有评估结果")
            return pd.DataFrame()

        comparison_df = pd.DataFrame(self.metrics).T
        comparison_df = comparison_df.sort_values("auc", ascending=False)

        return comparison_df


class SHAPAnalyzer:
    """SHAP可解释性分析器"""

    def __init__(self, model, X: pd.DataFrame):
        """
        初始化

        Args:
            model: 训练好的模型
            X: 特征数据
        """
        self.model = model
        self.X = X
        self.shap_values = None
        self.explainer = None

    def fit(self, sample_size: int = 100) -> None:
        """
        计算SHAP值

        Args:
            sample_size: 采样大小（加速计算）
        """
        try:
            import shap
        except ImportError:
            logger.error("请安装shap库: pip install shap")
            return

        # 采样
        if len(self.X) > sample_size:
            X_sample = shap.sample(self.X, sample_size)
        else:
            X_sample = self.X

        # 创建解释器
        model_name = type(self.model).__name__

        if model_name in ["RandomForestClassifier", "XGBClassifier"]:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.KernelExplainer(self.model.predict_proba, X_sample)

        self.shap_values = self.explainer.shap_values(X_sample)

        # 对于二分类，取正类的SHAP值
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]

        logger.info("SHAP值计算完成")

    def get_feature_importance(self) -> pd.DataFrame:
        """获取SHAP特征重要性"""
        if self.shap_values is None:
            raise ValueError("请先调用fit方法")

        # 计算平均绝对SHAP值
        mean_shap = np.abs(self.shap_values).mean(axis=0)

        importance_df = pd.DataFrame({
            "feature": self.X.columns,
            "shap_importance": mean_shap,
        })
        importance_df = importance_df.sort_values("shap_importance", ascending=False)

        return importance_df

    def explain_instance(self, idx: int) -> pd.DataFrame:
        """
        解释单个样本

        Args:
            idx: 样本索引

        Returns:
            该样本的SHAP值
        """
        if self.shap_values is None:
            raise ValueError("请先调用fit方法")

        instance_shap = pd.DataFrame({
            "feature": self.X.columns,
            "shap_value": self.shap_values[idx],
            "feature_value": self.X.iloc[idx].values,
        })
        instance_shap = instance_shap.sort_values("shap_value", key=abs, ascending=False)

        return instance_shap


def full_evaluation(
    model,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    model_name: str = "model",
) -> Tuple[Dict, ModelEvaluator]:
    """
    完整评估流程

    Args:
        model: 训练好的模型
        X_train, X_val, X_test: 特征数据
        y_train, y_val, y_test: 标签数据
        model_name: 模型名称

    Returns:
        评估指标和评估器
    """
    evaluator = ModelEvaluator()

    # 训练集评估
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)[:, 1] if hasattr(model, "predict_proba") else None
    evaluator.evaluate(y_train, y_train_pred, y_train_proba, f"{model_name}_train")

    # 验证集评估
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None
    evaluator.evaluate(y_val, y_val_pred, y_val_proba, f"{model_name}_val")

    # 测试集评估
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    test_metrics = evaluator.evaluate(y_test, y_test_pred, y_test_proba, f"{model_name}_test")

    # 混淆矩阵
    cm = evaluator.get_confusion_matrix(y_test, y_test_pred)
    logger.info(f"\n混淆矩阵:\n{cm}")

    # 分类报告
    report = evaluator.get_classification_report(y_test, y_test_pred)
    logger.info(f"\n分类报告:\n{report}")

    # 最优阈值
    if y_test_proba is not None:
        optimal_threshold, optimal_f1 = evaluator.find_optimal_threshold(
            y_test, y_test_proba, metric="f1"
        )

    return test_metrics, evaluator


if __name__ == "__main__":
    # 测试
    from data_loader import create_sample_data
    from preprocessing import full_preprocessing_pipeline
    from models import create_all_models

    df = create_sample_data(500)
    X_train, X_val, X_test, y_train, y_val, y_test, _ = full_preprocessing_pipeline(df)

    comparator = create_all_models()
    comparator.train_all(X_train, y_train)

    for name, model in comparator.models.items():
        print(f"\n评估模型: {name}")
        full_evaluation(model.model, X_train, X_val, X_test, y_train, y_val, y_test, name)
