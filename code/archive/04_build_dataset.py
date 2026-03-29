"""
CFPS 2022 分析数据集构建
=============================
目标：构建返贫风险分级预警模型所需的分析数据集
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# 路径设置
DATA_PATH = "E:/工作区/全国大学生统计建模大赛/data/raw/CFPSdata/CFPS2022Stata/CFPS2022Stata_解密信息参见Instructions/"
OUTPUT_PATH = "E:/工作区/全国大学生统计建模大赛/data/processed/"

# 创建输出目录
os.makedirs(OUTPUT_PATH, exist_ok=True)

print("=" * 70)
print("CFPS 2022 Analysis Dataset Construction")
print("=" * 70)

# ============================================================
# 1. 读取数据
# ============================================================
print("\n[Step 1] Loading raw data...")

print("  Loading person table...")
df_person = pd.read_stata(DATA_PATH + "cfps2022person_202410.dta", convert_categoricals=False)
print(f"    person: {df_person.shape[0]:,} rows x {df_person.shape[1]:,} cols")

print("  Loading famconf table...")
df_famconf = pd.read_stata(DATA_PATH + "cfps2022famconf_202410.dta", convert_categoricals=False)
print(f"    famconf: {df_famconf.shape[0]:,} rows x {df_famconf.shape[1]:,} cols")

print("  Loading famecon table...")
df_famecon = pd.read_stata(DATA_PATH + "cfps2022famecon_202410.dta", convert_categoricals=False)
print(f"    famecon: {df_famecon.shape[0]:,} rows x {df_famecon.shape[1]:,} cols")

# ============================================================
# 2. 提取所需变量
# ============================================================
print("\n[Step 2] Extracting required variables...")

# ------------------------------------------------------------
# 2.1 从famecon表提取家庭经济变量
# ------------------------------------------------------------
print("\n  2.1 Family economic variables (famecon)")

# 检查famecon表中存在的变量
famecon_available = ['fid22', 'fincome1_per', 'total_asset', 'houseasset_net',
                     'nonhousing_debts', 'house_debts', 'ftransfer_1', 'expense',
                     'med', 'food', 'epwelf', 'urban22', 'familysize22', 'provcd22']

famecon_vars_found = [v for v in famecon_available if v in df_famecon.columns]
print(f"    Found variables: {famecon_vars_found}")

df_famecon_extract = df_famecon[famecon_vars_found].copy()

# 重命名为更清晰的名称
rename_dict = {
    'provcd22': 'province'
}
df_famecon_extract = df_famecon_extract.rename(columns=rename_dict)

print(f"  Family economic variables extracted: {df_famecon_extract.shape}")

# ------------------------------------------------------------
# 2.2 从person表提取个体变量
# ------------------------------------------------------------
print("\n  2.2 Individual variables (person)")

# 检查person表中存在的变量
person_available = ['pid', 'fid22', 'age', 'gender', 'minzu', 'cfps2022eduy',
                    'employ', 'pension', 'qp201', 'qp301', 'cesd20sc',
                    'qp605_a_1', 'qp605_a_2', 'qp605_s_1']

person_vars_found = [v for v in person_available if v in df_person.columns]
print(f"    Found variables: {person_vars_found}")

df_person_extract = df_person[person_vars_found].copy()
print(f"  Individual variables extracted: {df_person_extract.shape}")

# ============================================================
# 3. 数据合并
# ============================================================
print("\n[Step 3] Merging data...")

# 以famecon为基础（家庭经济是核心）
df_analysis = df_famecon_extract.copy()
print(f"  Base data (famecon): {len(df_analysis):,} households")

# 计算家庭层面的个体变量聚合
print("  Aggregating individual variables to household level...")

def safe_mean(x):
    """安全计算均值，处理缺失值"""
    valid = x.dropna()
    return valid.mean() if len(valid) > 0 else np.nan

def safe_sum(x):
    """安全计算求和"""
    return x.notna().sum()

def calc_rate(x, value=1):
    """计算某值的比例"""
    valid = x.dropna()
    if len(valid) == 0:
        return np.nan
    return (valid == value).sum() / len(valid)

# 按家庭聚合
agg_dict = {
    'age': safe_mean,
    'gender': 'first',
    'minzu': 'first',
    'cfps2022eduy': safe_mean,
    'employ': safe_sum,
    'pension': lambda x: calc_rate(x, 1),
    'qp201': safe_mean,
    'qp301': lambda x: calc_rate(x, 1),  # 有慢性病的比例
    'cesd20sc': safe_mean,
    'qp605_a_1': lambda x: calc_rate(x, 1),  # 新农合
    'qp605_a_2': lambda x: calc_rate(x, 1),  # 城镇职工医保
    'qp605_s_1': lambda x: calc_rate(x, 1),  # 新农合（s系列）
}

# 只聚合存在的变量
existing_agg = {k: v for k, v in agg_dict.items() if k in df_person_extract.columns}

df_person_agg = df_person_extract.groupby('fid22').agg(existing_agg).reset_index()

# 重命名聚合后的列
agg_rename = {
    'age': 'avg_age',
    'gender': 'head_gender',
    'minzu': 'minority',
    'cfps2022eduy': 'avg_education',
    'employ': 'employ_count',
    'pension': 'pension_rate',
    'qp201': 'avg_health',
    'qp301': 'chronic_disease_rate',
    'cesd20sc': 'avg_depression',
    'qp605_a_1': 'nrms_rate',
    'qp605_a_2': 'urban_insurance_rate',
    'qp605_s_1': 'nrms_rate_s',
}
df_person_agg = df_person_agg.rename(columns={k: v for k, v in agg_rename.items() if k in df_person_agg.columns})

print(f"  Individual variables aggregated: {df_person_agg.shape}")

# 合并个体变量到家庭数据
df_analysis = df_analysis.merge(df_person_agg, on='fid22', how='left')
print(f"  After merging: {len(df_analysis):,} households, {df_analysis.shape[1]} variables")

# ============================================================
# 4. 筛选农村样本
# ============================================================
print("\n[Step 4] Filtering rural households...")

# 查看urban22分布
print(f"  urban22 distribution:")
print(f"    {df_analysis['urban22'].value_counts().head()}")

# urban22: 通常 0=农村, 1=城市, -8=缺失
# 筛选农村样本 (urban22 == 0)
df_rural = df_analysis[df_analysis['urban22'] == 0].copy()
print(f"  Rural households: {len(df_rural):,}")

# ============================================================
# 5. 构造衍生变量
# ============================================================
print("\n[Step 5] Creating derived variables...")

# 5.1 因变量：返贫状态
# 相对贫困线：农村人均收入中位数的40%
median_income = df_rural['fincome1_per'].median()
poverty_line = median_income * 0.4
print(f"  Rural per capita income median: {median_income:,.2f}")
print(f"  Relative poverty line (40%): {poverty_line:,.2f}")

df_rural['poverty'] = (df_rural['fincome1_per'] < poverty_line).astype(int)
print(f"  Poverty rate: {df_rural['poverty'].mean()*100:.2f}%")

# 5.2 自变量构造
print("\n  Creating independent variables:")

# 收入对数
df_rural['income_log'] = np.log1p(df_rural['fincome1_per'])

# 负债率
total_debt = df_rural['nonhousing_debts'].fillna(0) + df_rural['house_debts'].fillna(0)
df_rural['debt_ratio'] = total_debt / (df_rural['fincome1_per'] + 1)
df_rural['debt_ratio'] = df_rural['debt_ratio'].clip(upper=10)

# 资产对数
df_rural['asset_log'] = np.log1p(df_rural['total_asset'])

# 转移收入占比
df_rural['transfer_ratio'] = df_rural['ftransfer_1'] / (df_rural['fincome1_per'] + 1)
df_rural['transfer_ratio'] = df_rural['transfer_ratio'].clip(upper=1)

# 医疗支出占比
df_rural['medical_ratio'] = df_rural['med'] / (df_rural['expense'] + 1)
df_rural['medical_ratio'] = df_rural['medical_ratio'].clip(upper=1)

# 是否有慢性病患者
if 'chronic_disease_rate' in df_rural.columns:
    df_rural['has_chronic'] = (df_rural['chronic_disease_rate'] > 0).astype(int)
else:
    df_rural['has_chronic'] = 0

# 是否享受低保
df_rural['has_dibao'] = (df_rural['epwelf'] > 0).astype(int)

# 医保覆盖率（新农合为主）
if 'nrms_rate' in df_rural.columns:
    df_rural['insurance_rate'] = df_rural['nrms_rate'].fillna(0)
elif 'nrms_rate_s' in df_rural.columns:
    df_rural['insurance_rate'] = df_rural['nrms_rate_s'].fillna(0)
else:
    df_rural['insurance_rate'] = 0

# 是否少数民族 (minzu: 1=汉族, 其他=少数民族)
if 'minority' in df_rural.columns:
    df_rural['is_minority'] = (df_rural['minority'] != 1).astype(int)
else:
    df_rural['is_minority'] = 0

# 是否有失业（employ状态为5或其他特定值）
if 'employ_count' in df_rural.columns:
    # 简化：假设employ_count > 0 表示有就业信息
    df_rural['has_employment_info'] = (df_rural['employ_count'] > 0).astype(int)
else:
    df_rural['has_employment_info'] = 0

print(f"    income_log: mean={df_rural['income_log'].mean():.2f}")
print(f"    debt_ratio: mean={df_rural['debt_ratio'].mean():.4f}")
print(f"    asset_log: mean={df_rural['asset_log'].mean():.2f}")
print(f"    has_chronic: rate={df_rural['has_chronic'].mean()*100:.1f}%")
print(f"    has_dibao: rate={df_rural['has_dibao'].mean()*100:.1f}%")

# ============================================================
# 6. 选择最终变量
# ============================================================
print("\n[Step 6] Selecting final variables...")

final_var_mapping = {
    # 因变量
    'poverty': 'poverty',

    # 经济因素
    'income_log': 'income_log',
    'debt_ratio': 'debt_ratio',
    'asset_log': 'asset_log',
    'transfer_ratio': 'transfer_ratio',

    # 人力资本
    'avg_education': 'avg_education',
    'avg_health': 'avg_health',
    'has_chronic': 'has_chronic',
    'medical_ratio': 'medical_ratio',

    # 社会支持
    'insurance_rate': 'insurance_rate',
    'pension_rate': 'pension_rate',
    'has_dibao': 'has_dibao',

    # 控制变量
    'province': 'province',
    'familysize22': 'familysize22',
    'is_minority': 'is_minority',
    'avg_age': 'avg_age'
}

# 只选择存在的变量
existing_vars = [v for v in final_var_mapping.keys() if v in df_rural.columns]
df_final = df_rural[existing_vars].copy()

print(f"  Final dataset: {df_final.shape[0]:,} rows x {df_final.shape[1]} cols")
print(f"  Variables: {list(df_final.columns)}")

# ============================================================
# 7. 数据清洗
# ============================================================
print("\n[Step 7] Data cleaning...")

# 7.1 检查缺失值
print("\n  7.1 Missing values:")
missing = df_final.isnull().sum()
missing_pct = missing / len(df_final) * 100
for var in df_final.columns:
    if missing[var] > 0:
        print(f"    {var}: {missing[var]:,} ({missing_pct[var]:.1f}%)")

# 7.2 处理缺失值
print("\n  7.2 Handling missing values:")

# 删除关键变量缺失的样本
key_vars = ['poverty', 'income_log']
before_drop = len(df_final)
df_final = df_final.dropna(subset=[v for v in key_vars if v in df_final.columns])
print(f"    After dropping key missing: {len(df_final):,} rows (removed {before_drop - len(df_final)})")

# 对其他变量用中位数填充
for var in df_final.columns:
    if df_final[var].isnull().sum() > 0:
        if df_final[var].dtype in ['float64', 'int64']:
            df_final[var] = df_final[var].fillna(df_final[var].median())
            print(f"    {var}: filled with median")

# 7.3 处理异常值 (Winsorize)
print("\n  7.3 Winsorizing outliers:")

continuous_vars = ['income_log', 'debt_ratio', 'asset_log', 'transfer_ratio',
                   'avg_education', 'medical_ratio', 'avg_age', 'avg_health']

for var in continuous_vars:
    if var in df_final.columns:
        q1 = df_final[var].quantile(0.01)
        q99 = df_final[var].quantile(0.99)
        df_final[var] = df_final[var].clip(lower=q1, upper=q99)

print(f"    Winsorized: {continuous_vars}")

# ============================================================
# 8. 保存数据
# ============================================================
print("\n[Step 8] Saving processed data...")

# 保存为CSV
output_file = OUTPUT_PATH + "analysis_dataset_2022.csv"
df_final.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  Data saved: {output_file}")
print(f"  Final sample size: {len(df_final):,} households")

# 保存变量说明
var_desc = pd.DataFrame({
    'variable': list(df_final.columns),
    'description': [
        '返贫状态 (1=返贫, 0=未返贫)',
        '人均收入对数',
        '负债率',
        '资产对数',
        '转移收入占比',
        '平均教育年限',
        '自评健康 (越高越好)',
        '有慢性病患者 (1=是)',
        '医疗支出占比',
        '医保覆盖率',
        '养老保险覆盖率',
        '享受低保 (1=是)',
        '省份代码',
        '家庭规模',
        '少数民族 (1=是)',
        '平均年龄'
    ][:len(df_final.columns)]
})
var_desc.to_csv(OUTPUT_PATH + "variable_description.csv", index=False, encoding='utf-8-sig')
print(f"  Variable description saved: {OUTPUT_PATH}variable_description.csv")

# ============================================================
# 9. 输出摘要
# ============================================================
print("\n" + "=" * 70)
print("Dataset Construction Complete!")
print("=" * 70)

print(f"\nFinal Dataset Summary:")
print(f"  Sample size: {len(df_final):,} rural households")
print(f"  Variables: {df_final.shape[1]}")
print(f"  Poverty rate: {df_final['poverty'].mean()*100:.2f}%")

print(f"\nDescriptive Statistics:")
print(df_final.describe().round(2).to_string())

print("\n" + "=" * 70)
