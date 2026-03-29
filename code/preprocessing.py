# -*- coding: utf-8 -*-
"""
数据预处理模块 - 返贫风险预警模型
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional
import logging

from config import (
    TARGET_VARIABLE,
    CATEGORICAL_VARS,
    NUMERICAL_VARS,
    TEST_SIZE,
    VAL_SIZE,
    RANDOM_STATE,
    POVERTY_LINE,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputers = {}

    def check_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """检查缺失值情况"""
        missing_stats = pd.DataFrame({
            "missing_count": df.isnull().sum(),
            "missing_ratio": df.isnull().sum() / len(df) * 100,
        })
        missing_stats = missing_stats[missing_stats["missing_count"] > 0]
        missing_stats = missing_stats.sort_values("missing_ratio", ascending=False)

        if not missing_stats.empty:
            logger.info("缺失值统计:\n" + missing_stats.to_string())
        else:
            logger.info("无缺失值")

        return missing_stats

    def handle_missing(
        self,
        df: pd.DataFrame,
        strategy: str = "median",
        knn_neighbors: int = 5,
    ) -> pd.DataFrame:
        """
        处理缺失值

        Args:
            df: 输入DataFrame
            strategy: 填充策略，"mean", "median", "knn"
            knn_neighbors: KNN填充时的邻居数

        Returns:
            处理后的DataFrame
        """
        df = df.copy()

        # 分离数值列和类别列
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        # 数值变量填充
        if strategy == "knn":
            imputer = KNNImputer(n_neighbors=knn_neighbors)
            df[num_cols] = imputer.fit_transform(df[num_cols])
            self.imputers["numerical"] = imputer
        else:
            imputer = SimpleImputer(strategy=strategy)
            df[num_cols] = imputer.fit_transform(df[num_cols])
            self.imputers["numerical"] = imputer

        # 类别变量填充（用众数）
        if cat_cols:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])
            self.imputers["categorical"] = cat_imputer

        logger.info(f"缺失值处理完成，策略: {strategy}")
        return df

    def handle_outliers(
        self,
        df: pd.DataFrame,
        columns: List[str],
        method: str = "iqr",
        threshold: float = 3,
    ) -> pd.DataFrame:
        """
        处理异常值

        Args:
            df: 输入DataFrame
            columns: 需要处理的列
            method: 处理方法，"iqr" 或 "zscore"
            threshold: 阈值

        Returns:
            处理后的DataFrame
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                df[col] = df[col].clip(lower, upper)

            elif method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                z_scores = (df[col] - mean) / std
                outlier_mask = np.abs(z_scores) > threshold
                df.loc[outlier_mask, col] = df[col].median()

        logger.info(f"异常值处理完成，方法: {method}")
        return df

    def encode_categorical(
        self, df: pd.DataFrame, columns: List[str]
    ) -> pd.DataFrame:
        """
        编码类别变量

        Args:
            df: 输入DataFrame
            columns: 类别变量列名

        Returns:
            编码后的DataFrame
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        logger.info(f"类别变量编码完成: {columns}")
        return df

    def scale_features(
        self, df: pd.DataFrame, columns: List[str], fit: bool = True
    ) -> pd.DataFrame:
        """
        标准化特征

        Args:
            df: 输入DataFrame
            columns: 需要标准化的列
            fit: 是否拟合scaler

        Returns:
            标准化后的DataFrame
        """
        df = df.copy()

        if fit:
            df[columns] = self.scaler.fit_transform(df[columns])
        else:
            df[columns] = self.scaler.transform(df[columns])

        logger.info(f"特征标准化完成: {columns}")
        return df

    def create_target_variable(
        self,
        df: pd.DataFrame,
        income_col: str = "income",
        year_col: str = "year",
        method: str = "relative",
    ) -> pd.DataFrame:
        """
        创建目标变量（返贫状态）

        Args:
            df: 输入DataFrame
            income_col: 收入列名
            year_col: 年份列名
            method: 贫困线计算方法，"absolute" 或 "relative"

        Returns:
            添加目标变量后的DataFrame
        """
        df = df.copy()

        if method == "absolute":
            # 绝对贫困线
            threshold = POVERTY_LINE["absolute"]
        else:
            # 相对贫困线（中位数的40%）
            threshold = df[income_col].median() * POVERTY_LINE["relative_ratio"]

        df[TARGET_VARIABLE] = (df[income_col] < threshold).astype(int)

        logger.info(
            f"目标变量创建完成，贫困线: {threshold:.2f}, "
            f"返贫率: {df[TARGET_VARIABLE].mean():.2%}"
        )

        return df

    def split_data(
        self,
        df: pd.DataFrame,
        target_col: str = TARGET_VARIABLE,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        划分数据集

        Args:
            df: 输入DataFrame
            target_col: 目标变量列名

        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        # 分离特征和目标
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # 先划分出测试集
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        # 再从剩余数据中划分验证集
        val_size_adjusted = VAL_SIZE / (1 - TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_size_adjusted,
            random_state=RANDOM_STATE,
            stratify=y_temp,
        )

        logger.info(
            f"数据集划分完成: 训练集 {len(X_train)}, "
            f"验证集 {len(X_val)}, 测试集 {len(X_test)}"
        )

        return X_train, X_val, X_test, y_train, y_val, y_test


def full_preprocessing_pipeline(
    df: pd.DataFrame,
    target_col: str = TARGET_VARIABLE,
    categorical_cols: List[str] = None,
    numerical_cols: List[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, DataPreprocessor]:
    """
    完整预处理流水线

    Args:
        df: 原始DataFrame
        target_col: 目标变量列名
        categorical_cols: 类别变量列表
        numerical_cols: 数值变量列表

    Returns:
        处理后的训练/验证/测试数据，以及预处理器对象
    """
    preprocessor = DataPreprocessor()

    # 使用默认配置
    if categorical_cols is None:
        categorical_cols = [col for col in CATEGORICAL_VARS if col in df.columns]
    if numerical_cols is None:
        numerical_cols = [col for col in NUMERICAL_VARS if col in df.columns]

    # 1. 检查缺失值
    preprocessor.check_missing(df)

    # 2. 处理缺失值
    df = preprocessor.handle_missing(df, strategy="median")

    # 3. 处理异常值
    df = preprocessor.handle_outliers(df, numerical_cols, method="iqr")

    # 4. 编码类别变量
    df = preprocessor.encode_categorical(df, categorical_cols)

    # 5. 划分数据集
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(df, target_col)

    # 6. 标准化（只用训练集拟合）
    all_num_cols = [col for col in numerical_cols if col in X_train.columns]
    X_train = preprocessor.scale_features(X_train, all_num_cols, fit=True)
    X_val = preprocessor.scale_features(X_val, all_num_cols, fit=False)
    X_test = preprocessor.scale_features(X_test, all_num_cols, fit=False)

    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor


if __name__ == "__main__":
    # 测试
    from data_loader import create_sample_data

    df = create_sample_data(1000)
    result = full_preprocessing_pipeline(df)
    print("预处理测试完成")
