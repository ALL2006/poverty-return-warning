# -*- coding: utf-8 -*-
"""
CFPS 面板数据构建 (2018-2020-2022)
====================================
目标：构建三年追踪面板数据，计算收入稳定性等动态变量
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 路径配置
# ============================================================
BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"

PATH_2018 = BASE_PATH + "data/raw/CFPSdata/CFPS2018Stata/CFPS2018Stata/CFPS2018Stata_解密信息参见Instructions/"
PATH_2020 = BASE_PATH + "data/raw/CFPSdata/CFPS2020Stata/CFPS2020 Chinese version Stata/CFPS2020 Chinese version Stata/CFPS2020Stata/CFPS2020Stata_解密信息参见Instructions/CFPS2020Stata_解密信息参见Instructions/"
PATH_2022 = BASE_PATH + "data/raw/CFPSdata/CFPS2022Stata/CFPS2022Stata_解密信息参见Instructions/"

OUTPUT_PATH = BASE_PATH + "data/processed/"

os.makedirs(OUTPUT_PATH, exist_ok=True)

print("=" * 70)
print("CFPS Panel Data Construction (2018-2020-2022)")
print("=" * 70)

# ============================================================
# 1. 读取三年数据
# ============================================================
print("\n[Step 1] Loading CFPS 2018, 2020, 2022 data...")

# 2018
print("\n  Loading 2018 data...")
df18_famecon = pd.read_stata(PATH_2018 + "cfps2018famecon_202512.dta", convert_categoricals=False)
df18_person = pd.read_stata(PATH_2018 + "cfps2018person_202512.dta", convert_categoricals=False)
print(f"    2018 famecon: {df18_famecon.shape[0]:,} households")
print(f"    2018 person: {df18_person.shape[0]:,} individuals")

# 2020
print("\n  Loading 2020 data...")
df20_famecon = pd.read_stata(PATH_2020 + "cfps2020famecon_202306.dta", convert_categoricals=False)
df20_person = pd.read_stata(PATH_2020 + "cfps2020person_202306.dta", convert_categoricals=False)
print(f"    2020 famecon: {df20_famecon.shape[0]:,} households")
print(f"    2020 person: {df20_person.shape[0]:,} individuals")

# 2022
print("\n  Loading 2022 data...")
df22_famecon = pd.read_stata(PATH_2022 + "cfps2022famecon_202410.dta", convert_categoricals=False)
df22_person = pd.read_stata(PATH_2022 + "cfps2022person_202410.dta", convert_categoricals=False)
print(f"    2022 famecon: {df22_famecon.shape[0]:,} households")
print(f"    2022 person: {df22_person.shape[0]:,} individuals")

# ============================================================
# 2. 提取核心变量函数
# ============================================================
print("\n[Step 2] Defining variable extraction functions...")

def extract_family_vars(df, year):
    """从famecon表提取家庭经济变量"""

    # 年份对应的变量后缀
    suffix = str(year)[2:]

    # 基础变量
    base_vars = {
        'fid': f'fid{suffix}',
        'income_per': 'fincome1_per',  # 人均收入
        'income_total': 'fincome1',     # 家庭总收入
        'total_asset': 'total_asset',   # 总资产
        'house_asset': 'houseasset_net', # 净房产
        'nonhousing_debt': 'nonhousing_debts',  # 非住房债务
        'housing_debt': 'house_debts',  # 住房债务
        'transfer': 'ftransfer_1',      # 转移性收入
        'expense': 'expense',           # 总支出
        'med_expense': 'med',           # 医疗支出
        'food_expense': 'food',         # 食品支出
        'dibao': 'epwelf',              # 低保收入
        'urban': f'urban{suffix}',      # 城乡
        'province': f'provcd{suffix}',  # 省份
        'familysize': f'familysize{suffix}',  # 家庭规模
    }

    # 提取存在的变量
    extract_vars = {'fid': base_vars['fid']}
    for key, var in base_vars.items():
        if key != 'fid' and var in df.columns:
            extract_vars[key] = var

    df_extract = df[list(extract_vars.values())].copy()
    df_extract.columns = list(extract_vars.keys())

    # 添加年份
    df_extract['year'] = year

    return df_extract

def extract_person_agg(df_person, fid_col, year):
    """从person表聚合个体变量到家庭层面"""

    suffix = str(year)[2:]

    # 个体变量
    person_vars = {
        'fid': fid_col,
        'age': 'age',
        'gender': 'gender',
        'minzu': 'minzu',  # 民族
        'educ': f'cfps{year}eduy',  # 教育年限
        'employ': 'employ',  # 就业状态
        'pension': 'pension',  # 养老保险
        'health': 'qp201',  # 自评健康
        'chronic': 'qp301',  # 慢性病
    }

    # 检查存在的变量
    existing_vars = {}
    for key, var in person_vars.items():
        if var in df_person.columns:
            existing_vars[key] = var

    df_sub = df_person[list(existing_vars.values())].copy()
    df_sub.columns = list(existing_vars.keys())

    # 聚合函数
    def safe_mean(x):
        valid = x.dropna()
        return valid.mean() if len(valid) > 0 else np.nan

    def calc_rate(x, value=1):
        valid = x.dropna()
        if len(valid) == 0:
            return np.nan
        return (valid == value).sum() / len(valid)

    # 聚合
    agg_dict = {}
    if 'age' in df_sub.columns:
        agg_dict['age'] = safe_mean
    if 'gender' in df_sub.columns:
        agg_dict['gender'] = 'first'
    if 'minzu' in df_sub.columns:
        agg_dict['minzu'] = 'first'
    if 'educ' in df_sub.columns:
        agg_dict['educ'] = safe_mean
    if 'employ' in df_sub.columns:
        agg_dict['employ'] = lambda x: (x.dropna() > 0).sum()  # 有就业的人数
    if 'pension' in df_sub.columns:
        agg_dict['pension'] = lambda x: calc_rate(x, 1)
    if 'health' in df_sub.columns:
        agg_dict['health'] = safe_mean
    if 'chronic' in df_sub.columns:
        agg_dict['chronic'] = lambda x: calc_rate(x, 1)

    if agg_dict:
        df_agg = df_sub.groupby('fid').agg(agg_dict).reset_index()

        # 重命名
        rename = {
            'age': 'avg_age',
            'gender': 'head_gender',
            'minzu': 'minority',
            'educ': 'avg_education',
            'employ': 'employ_count',
            'pension': 'pension_rate',
            'health': 'avg_health',
            'chronic': 'chronic_rate'
        }
        df_agg = df_agg.rename(columns={k: v for k, v in rename.items() if k in df_agg.columns})

        return df_agg
    else:
        return pd.DataFrame({'fid': df_sub['fid'].unique()})

# ============================================================
# 3. 提取各年份数据
# ============================================================
print("\n[Step 3] Extracting variables for each year...")

# 2018
print("\n  Processing 2018...")
df18_family = extract_family_vars(df18_famecon, 2018)
df18_person_agg = extract_person_agg(df18_person, 'fid18', 2018)
df18 = df18_family.merge(df18_person_agg, on='fid', how='left')
print(f"    2018 merged: {len(df18):,} households")

# 2020
print("\n  Processing 2020...")
df20_family = extract_family_vars(df20_famecon, 2020)
df20_person_agg = extract_person_agg(df20_person, 'fid20', 2020)
df20 = df20_family.merge(df20_person_agg, on='fid', how='left')
print(f"    2020 merged: {len(df20):,} households")

# 2022
print("\n  Processing 2022...")
df22_family = extract_family_vars(df22_famecon, 2022)
df22_person_agg = extract_person_agg(df22_person, 'fid22', 2022)
df22 = df22_family.merge(df22_person_agg, on='fid', how='left')
print(f"    2022 merged: {len(df22):,} households")

# ============================================================
# 4. 通过fid18匹配构建面板
# ============================================================
print("\n[Step 4] Building panel through fid18 matching...")

# 获取2022数据中的fid18
df22['fid18'] = df22_famecon['fid18'].values
df20['fid18'] = df20_famecon['fid18'].values

# 筛选有fid18的样本
df22_panel = df22[df22['fid18'].notna()].copy()
df20_panel = df20[df20['fid18'].notna()].copy()
df18_panel = df18.copy()

print(f"  2018 households: {len(df18_panel):,}")
print(f"  2020 with fid18: {len(df20_panel):,}")
print(f"  2022 with fid18: {len(df22_panel):,}")

# 重命名列以便合并
df18_panel = df18_panel.add_prefix('y18_')
df18_panel = df18_panel.rename(columns={'y18_fid': 'fid18', 'y18_year': 'year18'})

df20_panel = df20_panel.add_prefix('y20_')
df20_panel = df20_panel.rename(columns={'y20_fid': 'fid20', 'y20_fid18': 'fid18', 'y20_year': 'year20'})

df22_panel = df22_panel.add_prefix('y22_')
df22_panel = df22_panel.rename(columns={'y22_fid': 'fid22', 'y22_fid18': 'fid18', 'y22_year': 'year22'})

# 合并三年数据
print("\n  Merging panel data...")
panel = df18_panel.merge(df20_panel[['fid18'] + [c for c in df20_panel.columns if c.startswith('y20_')]],
                          on='fid18', how='inner')
panel = panel.merge(df22_panel[['fid18'] + [c for c in df22_panel.columns if c.startswith('y22_')]],
                    on='fid18', how='inner')

print(f"  Panel households (2018+2020+2022): {len(panel):,}")

# ============================================================
# 5. 筛选农村样本
# ============================================================
print("\n[Step 5] Filtering rural households...")

# 以2022年的城乡状态为准
if 'y22_urban' in panel.columns:
    print(f"  2022 urban distribution: {panel['y22_urban'].value_counts().head().to_dict()}")
    panel_rural = panel[panel['y22_urban'] == 0].copy()
    print(f"  Rural households (2022): {len(panel_rural):,}")
else:
    print("  Warning: urban variable not found, using all samples")
    panel_rural = panel.copy()

# ============================================================
# 6. 计算收入稳定性 (核心创新变量)
# ============================================================
print("\n[Step 6] Calculating income stability...")

# 提取三年收入
income_cols = ['y18_income_per', 'y20_income_per', 'y22_income_per']

# 检查列是否存在
for col in income_cols:
    if col not in panel_rural.columns:
        print(f"  Warning: {col} not found")

# 计算收入稳定性（变异系数的倒数，越稳定越高）
def calc_income_stability(row):
    """计算收入稳定性：1 / (std/mean)"""
    incomes = []
    for col in income_cols:
        if col in row.index and pd.notna(row[col]) and row[col] > 0:
            incomes.append(row[col])

    if len(incomes) >= 2:
        mean_inc = np.mean(incomes)
        std_inc = np.std(incomes)
        if mean_inc > 0 and std_inc > 0:
            cv = std_inc / mean_inc  # 变异系数
            return 1 / cv  # 稳定性 = 1/CV，越大越稳定
        elif mean_inc > 0 and std_inc == 0:
            return 10.0  # 完全稳定
    return np.nan

panel_rural['income_stability'] = panel_rural.apply(calc_income_stability, axis=1)

# 填充缺失值
panel_rural['income_stability'] = panel_rural['income_stability'].fillna(
    panel_rural['income_stability'].median()
)

# 限制极端值
panel_rural['income_stability'] = panel_rural['income_stability'].clip(upper=10)

print(f"  Income stability calculated: mean={panel_rural['income_stability'].mean():.3f}, "
      f"median={panel_rural['income_stability'].median():.3f}")

# ============================================================
# 7. 计算收入变化趋势
# ============================================================
print("\n[Step 7] Calculating income trends...")

# 收入增长率
def calc_growth_rate(row, col1, col2):
    """计算增长率"""
    if col1 in row.index and col2 in row.index:
        v1, v2 = row[col1], row[col2]
        if pd.notna(v1) and pd.notna(v2) and v1 > 0:
            return (v2 - v1) / v1
    return np.nan

# 2018-2020增长率
panel_rural['income_growth_18_20'] = panel_rural.apply(
    lambda r: calc_growth_rate(r, 'y18_income_per', 'y20_income_per'), axis=1
)

# 2020-2022增长率
panel_rural['income_growth_20_22'] = panel_rural.apply(
    lambda r: calc_growth_rate(r, 'y20_income_per', 'y22_income_per'), axis=1
)

# 总增长率 2018-2022
panel_rural['income_growth_total'] = panel_rural.apply(
    lambda r: calc_growth_rate(r, 'y18_income_per', 'y22_income_per'), axis=1
)

# 填充缺失值
for col in ['income_growth_18_20', 'income_growth_20_22', 'income_growth_total']:
    panel_rural[col] = panel_rural[col].fillna(0)
    panel_rural[col] = panel_rural[col].clip(lower=-1, upper=5)  # 限制极端值

print(f"  Income growth 2018-2022: mean={panel_rural['income_growth_total'].mean()*100:.1f}%")

# ============================================================
# 8. 计算返贫状态（因变量）
# ============================================================
print("\n[Step 8] Defining poverty status...")

# 以2022年为基准计算返贫状态
# 相对贫困线：农村人均收入中位数的40%
median_income_22 = panel_rural['y22_income_per'].median()
poverty_line = median_income_22 * 0.4

print(f"  2022 rural income median: {median_income_22:,.2f}")
print(f"  Relative poverty line (40%): {poverty_line:,.2f}")

# 2022年返贫状态
panel_rural['poverty_2022'] = (panel_rural['y22_income_per'] < poverty_line).astype(int)

# 动态返贫：2018年非贫困但2022年贫困
if 'y18_income_per' in panel_rural.columns:
    median_income_18 = panel_rural['y18_income_per'].median()
    poverty_line_18 = median_income_18 * 0.4

    # 2018年非贫困
    non_poor_2018 = panel_rural['y18_income_per'] >= poverty_line_18

    # 2022年贫困
    poor_2022 = panel_rural['y22_income_per'] < poverty_line

    # 动态返贫
    panel_rural['poverty_dynamic'] = ((non_poor_2018) & (poor_2022)).astype(int)

    print(f"  2018 poverty line: {poverty_line_18:,.2f}")
    print(f"  Poverty rate 2022: {panel_rural['poverty_2022'].mean()*100:.2f}%")
    print(f"  Dynamic poverty rate (fell into poverty): {panel_rural['poverty_dynamic'].mean()*100:.2f}%")

# ============================================================
# 9. 构造其他衍生变量
# ============================================================
print("\n[Step 9] Creating derived variables (2022)...")

# 使用2022年数据构造变量

# 收入对数
panel_rural['income_log'] = np.log1p(panel_rural['y22_income_per'])

# 负债率
if 'y22_nonhousing_debt' in panel_rural.columns and 'y22_housing_debt' in panel_rural.columns:
    total_debt = panel_rural['y22_nonhousing_debt'].fillna(0) + panel_rural['y22_housing_debt'].fillna(0)
    panel_rural['debt_ratio'] = total_debt / (panel_rural['y22_income_per'] + 1)
    panel_rural['debt_ratio'] = panel_rural['debt_ratio'].clip(upper=10)
else:
    panel_rural['debt_ratio'] = 0

# 资产对数
if 'y22_total_asset' in panel_rural.columns:
    panel_rural['asset_log'] = np.log1p(panel_rural['y22_total_asset'])
else:
    panel_rural['asset_log'] = 0

# 转移收入占比
if 'y22_transfer' in panel_rural.columns:
    panel_rural['transfer_ratio'] = panel_rural['y22_transfer'] / (panel_rural['y22_income_per'] + 1)
    panel_rural['transfer_ratio'] = panel_rural['transfer_ratio'].clip(upper=1)
else:
    panel_rural['transfer_ratio'] = 0

# 医疗支出占比
if 'y22_med_expense' in panel_rural.columns and 'y22_expense' in panel_rural.columns:
    panel_rural['medical_ratio'] = panel_rural['y22_med_expense'] / (panel_rural['y22_expense'] + 1)
    panel_rural['medical_ratio'] = panel_rural['medical_ratio'].clip(upper=1)
else:
    panel_rural['medical_ratio'] = 0

# 是否享受低保
if 'y22_dibao' in panel_rural.columns:
    panel_rural['has_dibao'] = (panel_rural['y22_dibao'] > 0).astype(int)
else:
    panel_rural['has_dibao'] = 0

# 是否有慢性病患者
if 'y22_chronic_rate' in panel_rural.columns:
    panel_rural['has_chronic'] = (panel_rural['y22_chronic_rate'] > 0).astype(int)
else:
    panel_rural['has_chronic'] = 0

# 是否少数民族
if 'y22_minority' in panel_rural.columns:
    panel_rural['is_minority'] = (panel_rural['y22_minority'] != 1).astype(int)
else:
    panel_rural['is_minority'] = 0

# 复制其他变量
var_mapping = {
    'y22_avg_education': 'avg_education',
    'y22_avg_health': 'avg_health',
    'y22_pension_rate': 'pension_rate',
    'y22_province': 'province',
    'y22_familysize': 'familysize',
    'y22_avg_age': 'avg_age'
}

for old_col, new_col in var_mapping.items():
    if old_col in panel_rural.columns:
        panel_rural[new_col] = panel_rural[old_col]
    else:
        panel_rural[new_col] = 0

print(f"  Variables created: {['income_log', 'debt_ratio', 'asset_log', 'transfer_ratio', 'medical_ratio', 'income_stability']}")

# ============================================================
# 10. 选择最终变量并保存
# ============================================================
print("\n[Step 10] Selecting final variables and saving...")

# 最终变量列表
final_vars = [
    # ID
    'fid18', 'fid20', 'fid22',

    # 因变量
    'poverty_2022', 'poverty_dynamic',

    # 核心特征（2022年）
    'income_log', 'debt_ratio', 'asset_log', 'transfer_ratio',
    'avg_education', 'avg_health', 'has_chronic', 'medical_ratio',
    'pension_rate', 'has_dibao',
    'province', 'familysize', 'is_minority', 'avg_age',

    # 面板特有变量
    'income_stability',
    'income_growth_18_20', 'income_growth_20_22', 'income_growth_total',

    # 原始收入（用于分析）
    'y18_income_per', 'y20_income_per', 'y22_income_per'
]

# 选择存在的变量
existing_vars = [v for v in final_vars if v in panel_rural.columns]
df_final = panel_rural[existing_vars].copy()

print(f"  Final panel: {len(df_final):,} households, {df_final.shape[1]} variables")

# 数据清洗
print("\n  Data cleaning...")

# 处理缺失值
for var in df_final.columns:
    if df_final[var].isnull().sum() > 0:
        if df_final[var].dtype in ['float64', 'int64']:
            df_final[var] = df_final[var].fillna(df_final[var].median())

# Winsorize连续变量
continuous_vars = ['income_log', 'debt_ratio', 'asset_log', 'transfer_ratio',
                   'avg_education', 'medical_ratio', 'avg_age', 'avg_health',
                   'income_stability', 'income_growth_total']

for var in continuous_vars:
    if var in df_final.columns:
        q1 = df_final[var].quantile(0.01)
        q99 = df_final[var].quantile(0.99)
        df_final[var] = df_final[var].clip(lower=q1, upper=q99)

# 保存
output_file = OUTPUT_PATH + "panel_dataset_2018_2022.csv"
df_final.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"\n  Saved: {output_file}")

# 保存变量说明
var_desc = pd.DataFrame({
    'variable': list(df_final.columns),
    'description': [
        '2018家庭ID', '2020家庭ID', '2022家庭ID',
        '2022年返贫状态', '动态返贫（2018非贫→2022贫困）',
        '人均收入对数', '负债率', '资产对数', '转移收入占比',
        '平均教育年限', '自评健康', '有慢性病患者', '医疗支出占比',
        '养老保险覆盖率', '享受低保',
        '省份代码', '家庭规模', '少数民族', '平均年龄',
        '收入稳定性（1/变异系数）',
        '收入增长率2018-2020', '收入增长率2020-2022', '总收入增长率2018-2022',
        '2018人均收入', '2020人均收入', '2022人均收入'
    ][:len(df_final.columns)]
})
var_desc.to_csv(OUTPUT_PATH + "panel_variable_description.csv", index=False, encoding='utf-8-sig')
print(f"  Variable description saved")

# ============================================================
# 11. 输出摘要
# ============================================================
print("\n" + "=" * 70)
print("Panel Data Construction Complete!")
print("=" * 70)

print(f"\nPanel Summary:")
print(f"  Sample size: {len(df_final):,} rural households (tracked 2018-2020-2022)")
print(f"  Variables: {df_final.shape[1]}")
print(f"  Poverty rate 2022: {df_final['poverty_2022'].mean()*100:.2f}%")
if 'poverty_dynamic' in df_final.columns:
    print(f"  Dynamic poverty rate: {df_final['poverty_dynamic'].mean()*100:.2f}%")
print(f"  Income stability: mean={df_final['income_stability'].mean():.3f}")

print(f"\nDescriptive Statistics (key variables):")
key_vars = ['income_stability', 'income_growth_total', 'income_log', 'asset_log',
            'avg_education', 'avg_health', 'has_chronic', 'has_dibao']
key_vars_exist = [v for v in key_vars if v in df_final.columns]
print(df_final[key_vars_exist].describe().round(3).to_string())

print("\n" + "=" * 70)
