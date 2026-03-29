# -*- coding: utf-8 -*-
"""
配置文件 - 返贫风险预警模型
"""

import os
from pathlib import Path

# ==================== 路径配置 ====================
# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据路径
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# 输出路径
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

# 论文路径
PAPER_DIR = PROJECT_ROOT / "paper"

# 确保目录存在
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, TABLES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ==================== 数据配置 ====================
# CFPS数据文件名
CFPS_DATA_FILES = {
    "2014": "cfps2014.dta",
    "2016": "cfps2016.dta",
    "2018": "cfps2018.dta",
    "2020": "cfps2020.dta",
    "2022": "cfps2022.dta",
}

# 贫困线标准（年人均收入，单位：元）
POVERTY_LINE = {
    "absolute": 4000,  # 绝对贫困线
    "relative_ratio": 0.4,  # 相对贫困线（中位数的40%）
}

# ==================== 模型配置 ====================
# 随机森林参数
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": 42,
}

# XGBoost参数
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# SVM参数
SVM_PARAMS = {
    "C": 1.0,
    "kernel": "rbf",
    "probability": True,
    "random_state": 42,
}

# 逻辑回归参数
LOGIT_PARAMS = {
    "max_iter": 1000,
    "random_state": 42,
}

# ==================== 训练配置 ====================
# 数据集划分比例
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # 从训练集中划分

# 交叉验证折数
CV_FOLDS = 5

# 随机种子
RANDOM_STATE = 42

# ==================== 阈值配置（统一） ====================
# 【重要】所有脚本统一使用以下阈值
# 最优阈值通过5折交叉验证确定（平衡F1）

# 主要阈值（平衡F1）
OPTIMAL_THRESHOLD = 0.40

# 风险分级阈值
HIGH_RISK_THRESHOLD = 0.60  # 高风险：概率>0.60
MEDIUM_RISK_THRESHOLD = 0.30  # 中风险：0.30-0.60
# 低风险：<0.30

# 高召回场景（漏判成本高）
HIGH_RECALL_THRESHOLD = 0.20

# 高精确场景（误判成本高）
HIGH_PRECISION_THRESHOLD = 0.50

# ==================== 特征配置 ====================
# 目标变量
TARGET_VARIABLE = "poverty_status"

# 特征变量列表（将在preprocessing中动态生成）
FEATURE_VARIABLES = []

# 类别变量（需要编码）
CATEGORICAL_VARS = [
    "province",
    "minority",
    "dibao",
    "disaster_affected",
    "unemployment",
]

# 数值变量（需要标准化）
NUMERICAL_VARS = [
    "income",
    "income_stability",
    "debt_ratio",
    "asset_value",
    "transfer_income",
    "labor_num",
    "avg_education",
    "health_status",
    "chronic_disease",
    "medical_expense",
    "medical_insurance",
    "pension_insurance",
    "social_capital",
    "education_burden",
]

# ==================== 可视化配置 ====================
# 图表字体
FONT_FAMILY = "SimHei"  # 中文显示

# 图表尺寸
FIGURE_SIZE = (10, 6)

# 颜色方案
COLORS = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "success": "#28A745",
    "warning": "#FFC107",
    "danger": "#DC3545",
}

# ==================== 日志配置 ====================
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
