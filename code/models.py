# -*- coding: utf-8 -*-
"""
模型定义模块 - 返贫风险预警模型
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from typing import Dict, Any, Tuple, Optional
import logging
import joblib

from config import (
    RF_PARAMS,
    XGB_PARAMS,
    SVM_PARAMS,
    LOGIT_PARAMS,
    CV_FOLDS,
    RANDOM_STATE,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseModel:
    """模型基类"""

    def __init__(self, model: Any, name: str):
        self.model = model
        self.name = name
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        """训练模型"""
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info(f"{self.name} 模型训练完成")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """预测"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """预测概率"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        return self.model.predict_proba(X)

    def save(self, filepath: str) -> None:
        """保存模型"""
        joblib.dump(self.model, filepath)
        logger.info(f"模型已保存: {filepath}")

    def load(self, filepath: str) -> None:
        """加载模型"""
        self.model = joblib.load(filepath)
        self.is_fitted = True
        logger.info(f"模型已加载: {filepath}")


class LogisticRegressionModel(BaseModel):
    """逻辑回归模型"""

    def __init__(self, params: Dict = None):
        final_params = {**LOGIT_PARAMS, **(params or {})}
        model = LogisticRegression(**final_params)
        super().__init__(model, "Logistic Regression")

    def get_coefficients(self, feature_names: list) -> pd.DataFrame:
        """获取特征系数（可解释性）"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")

        coef_df = pd.DataFrame({
            "feature": feature_names,
            "coefficient": self.model.coef_[0],
            "odds_ratio": np.exp(self.model.coef_[0]),
        })
        coef_df = coef_df.sort_values("coefficient", key=abs, ascending=False)

        return coef_df


class RandomForestModel(BaseModel):
    """随机森林模型"""

    def __init__(self, params: Dict = None):
        final_params = {**RF_PARAMS, **(params or {})}
        model = RandomForestClassifier(**final_params)
        super().__init__(model, "Random Forest")

    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """获取特征重要性"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": self.model.feature_importances_,
        })
        importance_df = importance_df.sort_values("importance", ascending=False)

        return importance_df


class XGBoostModel(BaseModel):
    """XGBoost模型"""

    def __init__(self, params: Dict = None):
        final_params = {**XGB_PARAMS, **(params or {})}
        model = XGBClassifier(**final_params)
        super().__init__(model, "XGBoost")

    def get_feature_importance(self, feature_names: list, importance_type: str = "gain") -> pd.DataFrame:
        """获取特征重要性"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")

        importance = self.model.get_booster().get_score(importance_type=importance_type)

        # 确保所有特征都有值
        full_importance = {}
        for i, name in enumerate(feature_names):
            key = f"f{i}"
            full_importance[name] = importance.get(key, 0)

        importance_df = pd.DataFrame({
            "feature": list(full_importance.keys()),
            "importance": list(full_importance.values()),
        })
        importance_df = importance_df.sort_values("importance", ascending=False)

        return importance_df


class SVMModel(BaseModel):
    """支持向量机模型"""

    def __init__(self, params: Dict = None):
        final_params = {**SVM_PARAMS, **(params or {})}
        model = SVC(**final_params)
        super().__init__(model, "SVM")


class ModelComparator:
    """模型比较器"""

    def __init__(self):
        self.models: Dict[str, BaseModel] = {}
        self.results: Dict[str, Dict] = {}

    def add_model(self, model: BaseModel) -> None:
        """添加模型"""
        self.models[model.name] = model
        logger.info(f"添加模型: {model.name}")

    def train_all(self, X: pd.DataFrame, y: pd.Series) -> None:
        """训练所有模型"""
        for name, model in self.models.items():
            logger.info(f"训练模型: {name}")
            model.fit(X, y)

    def cross_validate_all(self, X: pd.DataFrame, y: pd.Series, cv: int = CV_FOLDS) -> pd.DataFrame:
        """交叉验证所有模型"""
        cv_results = []

        for name, model in self.models.items():
            scores = cross_val_score(model.model, X, y, cv=cv, scoring="roc_auc")
            cv_results.append({
                "model": name,
                "mean_auc": scores.mean(),
                "std_auc": scores.std(),
                "min_auc": scores.min(),
                "max_auc": scores.max(),
            })
            logger.info(f"{name} - AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")

        return pd.DataFrame(cv_results)

    def grid_search(
        self,
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        param_grid: Dict,
        cv: int = CV_FOLDS,
    ) -> Tuple[Any, Dict]:
        """
        网格搜索调参

        Args:
            model_name: 模型名称
            X: 特征
            y: 目标
            param_grid: 参数网格
            cv: 交叉验证折数

        Returns:
            最佳模型和最佳参数
        """
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在")

        model = self.models[model_name].model

        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=1,
        )
        grid_search.fit(X, y)

        logger.info(f"{model_name} 最佳参数: {grid_search.best_params_}")
        logger.info(f"{model_name} 最佳AUC: {grid_search.best_score_:.4f}")

        # 更新模型
        self.models[model_name].model = grid_search.best_estimator_
        self.models[model_name].is_fitted = True

        return grid_search.best_estimator_, grid_search.best_params_


def create_all_models() -> ModelComparator:
    """创建所有模型实例"""
    comparator = ModelComparator()

    comparator.add_model(LogisticRegressionModel())
    comparator.add_model(RandomForestModel())
    comparator.add_model(XGBoostModel())
    comparator.add_model(SVMModel())

    return comparator


if __name__ == "__main__":
    # 测试
    from data_loader import create_sample_data
    from preprocessing import full_preprocessing_pipeline

    df = create_sample_data(500)
    X_train, X_val, X_test, y_train, y_val, y_test, _ = full_preprocessing_pipeline(df)

    comparator = create_all_models()
    cv_results = comparator.cross_validate_all(X_train, y_train)
    print(cv_results)
