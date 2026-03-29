# -*- coding: utf-8 -*-
"""
数据加载模块 - 返贫风险预警模型
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, CFPS_DATA_FILES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CFPSDataLoader:
    """CFPS数据加载器"""

    def __init__(self, data_dir: Path = RAW_DATA_DIR):
        self.data_dir = data_dir
        self.data_cache: Dict[str, pd.DataFrame] = {}

    def load_single_year(self, year: str, file_type: str = "dta") -> pd.DataFrame:
        """
        加载单年CFPS数据

        Args:
            year: 年份，如 "2014", "2016"
            file_type: 文件类型，"dta", "csv", "sav"

        Returns:
            DataFrame
        """
        file_name = CFPS_DATA_FILES.get(year, f"cfps{year}.{file_type}")
        file_path = self.data_dir / file_name

        if not file_path.exists():
            logger.error(f"数据文件不存在: {file_path}")
            raise FileNotFoundError(f"找不到数据文件: {file_path}")

        logger.info(f"加载数据: {file_path}")

        if file_type == "dta":
            df = pd.read_stata(file_path)
        elif file_type == "csv":
            df = pd.read_csv(file_path)
        elif file_type == "sav":
            df = pd.read_spss(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")

        self.data_cache[year] = df
        logger.info(f"数据加载完成: {df.shape[0]} 行, {df.shape[1]} 列")

        return df

    def load_multiple_years(
        self, years: List[str], file_type: str = "dta"
    ) -> Dict[str, pd.DataFrame]:
        """
        加载多年CFPS数据

        Args:
            years: 年份列表
            file_type: 文件类型

        Returns:
            字典，键为年份，值为DataFrame
        """
        data_dict = {}
        for year in years:
            try:
                data_dict[year] = self.load_single_year(year, file_type)
            except FileNotFoundError as e:
                logger.warning(f"跳过 {year} 年数据: {e}")
                continue

        return data_dict

    def merge_panel_data(
        self,
        years: List[str],
        id_vars: List[str],
        merge_vars: List[str],
    ) -> pd.DataFrame:
        """
        合并面板数据

        Args:
            years: 年份列表
            id_vars: 用于合并的ID变量
            merge_vars: 需要保留的变量列表

        Returns:
            合并后的面板数据
        """
        data_dict = self.load_multiple_years(years)

        if not data_dict:
            raise ValueError("没有成功加载任何年份数据")

        # 为每个DataFrame添加年份标识
        dfs = []
        for year, df in data_dict.items():
            df_subset = df[id_vars + merge_vars].copy()
            df_subset["year"] = int(year)
            dfs.append(df_subset)

        # 纵向合并
        panel_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"面板数据合并完成: {panel_df.shape}")

        return panel_df

    def save_processed_data(
        self, df: pd.DataFrame, filename: str = "processed_data.csv"
    ) -> None:
        """保存处理后的数据"""
        save_path = PROCESSED_DATA_DIR / filename
        df.to_csv(save_path, index=False, encoding="utf-8-sig")
        logger.info(f"数据已保存: {save_path}")


class NationalStatsLoader:
    """国家统计局数据加载器"""

    def __init__(self, data_dir: Path = RAW_DATA_DIR):
        self.data_dir = data_dir

    def load_provincial_income(self, filename: str = "provincial_income.xlsx") -> pd.DataFrame:
        """加载省级农村居民收入数据"""
        file_path = self.data_dir / filename
        if file_path.exists():
            return pd.read_excel(file_path)
        else:
            logger.warning(f"省级收入数据文件不存在: {file_path}")
            return pd.DataFrame()

    def load_poverty_data(self, filename: str = "poverty_monitor.xlsx") -> pd.DataFrame:
        """加载贫困监测数据"""
        file_path = self.data_dir / filename
        if file_path.exists():
            return pd.read_excel(file_path)
        else:
            logger.warning(f"贫困监测数据文件不存在: {file_path}")
            return pd.DataFrame()


def create_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    创建示例数据（用于测试和开发阶段）

    Args:
        n_samples: 样本数量

    Returns:
        示例DataFrame
    """
    np.random.seed(42)

    data = {
        # 基本信息
        "household_id": range(1, n_samples + 1),
        "province": np.random.choice(["四川", "贵州", "云南", "甘肃", "河南"], n_samples),
        "year": np.random.choice([2014, 2016, 2018, 2020, 2022], n_samples),

        # 经济因素
        "income": np.random.lognormal(9, 0.5, n_samples),  # 对数正态分布
        "income_stability": np.random.uniform(0.1, 0.5, n_samples),
        "debt_ratio": np.random.beta(2, 5, n_samples),
        "asset_value": np.random.lognormal(10, 0.8, n_samples),
        "transfer_income": np.random.beta(1, 4, n_samples),

        # 人力资本
        "labor_num": np.random.poisson(2, n_samples) + 1,
        "avg_education": np.random.normal(8, 3, n_samples).clip(0, 16),
        "health_status": np.random.randint(1, 6, n_samples),
        "chronic_disease": np.random.binomial(1, 0.3, n_samples),
        "medical_expense": np.random.beta(1, 10, n_samples),

        # 社会支持
        "medical_insurance": np.random.beta(5, 1, n_samples),
        "pension_insurance": np.random.beta(3, 2, n_samples),
        "dibao": np.random.binomial(1, 0.15, n_samples),
        "social_capital": np.random.normal(0.5, 0.2, n_samples).clip(0, 1),

        # 外部冲击
        "disaster_affected": np.random.binomial(1, 0.1, n_samples),
        "unemployment": np.random.binomial(1, 0.2, n_samples),
        "education_burden": np.random.beta(1, 8, n_samples),

        # 控制变量
        "household_size": np.random.poisson(3, n_samples) + 1,
        "minority": np.random.binomial(1, 0.2, n_samples),
    }

    df = pd.DataFrame(data)

    # 生成目标变量（返贫状态）
    # 基于特征组合生成，使模型有意义
    poverty_prob = (
        0.1
        - 0.3 * (np.log(df["income"]) - 9) / 0.5
        + 0.2 * df["debt_ratio"]
        + 0.15 * df["chronic_disease"]
        - 0.1 * df["medical_insurance"]
        + 0.1 * df["disaster_affected"]
        + np.random.normal(0, 0.1, n_samples)
    )
    poverty_prob = poverty_prob.clip(0, 1)
    df["poverty_status"] = (np.random.random(n_samples) < poverty_prob).astype(int)

    logger.info(f"示例数据创建完成: {df.shape}")
    logger.info(f"返贫率: {df['poverty_status'].mean():.2%}")

    return df


if __name__ == "__main__":
    # 测试：创建示例数据
    sample_df = create_sample_data(1000)
    sample_df.to_csv(PROCESSED_DATA_DIR / "sample_data.csv", index=False)
    print("示例数据已保存")
