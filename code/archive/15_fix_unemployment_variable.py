# -*- coding: utf-8 -*-
"""
修复失业率变量计算
==================
重新从CFPS数据中正确提取失业率变量
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
PATH_2022 = BASE_PATH + "data/raw/CFPSdata/CFPS2022Stata/CFPS2022Stata_解密信息参见Instructions/"
OUTPUT_PATH = BASE_PATH + "data/processed/"

print("=" * 70)
print("Fixing Unemployment Variable Calculation")
print("=" * 70)

# ============================================================
# 1. 读取数据
# ============================================================
print("\n[Step 1] Loading CFPS 2022 person data...")

df_person = pd.read_stata(PATH_2022 + "cfps2022person_202410.dta", convert_categoricals=False)
print(f"  Person data: {len(df_person):,} individuals")

# ============================================================
# 2. 检查就业相关变量的编码
# ============================================================
print("\n[Step 2] Checking employment-related variables...")

# 检查employ变量的取值
if 'employ' in df_person.columns:
    print(f"\n  'employ' variable distribution:")
    print(df_person['employ'].value_counts().head(20))

# 检查其他可能的就业变量
employ_vars = [col for col in df_person.columns if 'employ' in col.lower() or 'work' in col.lower()]
print(f"\n  Employment-related variables: {employ_vars[:10]}")

# 检查劳动状态变量
labor_vars = [col for col in df_person.columns if 'labor' in col.lower() or 'work' in col.lower()]
print(f"  Labor-related variables: {labor_vars[:10]}")

# 检查qg开头的变量（工作相关）
qg_vars = [col for col in df_person.columns if col.startswith('qg')]
print(f"  QG variables (work status): {qg_vars[:10]}")

# ============================================================
# 3. 根据CFPS编码手册重新定义失业
# ============================================================
print("\n[Step 3] Redefining unemployment based on CFPS coding...")

# CFPS 2022 就业状态变量 (employ) 编码说明:
# 根据CFPS编码手册，employ变量表示被访者的就业状态
# 常见编码：
# -8 = 不适用（可能是学生、退休人员等）
# -1 = 不知道
# -2 = 拒绝回答
# -10 = 缺失
# 1 = 雇主/自营
# 2 = 雇员
# 3 = 务农
# 4 = 家庭帮工
# 0 = 从未工作过

# 另外需要检查 qp1 变量（工作状态）
if 'qp1' in df_person.columns:
    print(f"\n  'qp1' variable distribution:")
    print(df_person['qp1'].value_counts().head(20))

# 检查 qg1 变量（目前是否有工作）
if 'qg1' in df_person.columns:
    print(f"\n  'qg1' variable distribution:")
    print(df_person['qg1'].value_counts().head(20))

# ============================================================
# 4. 正确的失业率计算方法
# ============================================================
print("\n[Step 4] Correcting unemployment calculation...")

def calc_unemployment_rate_corrected(group):
    """
    正确计算家庭失业率

    定义：
    - 劳动力：16-65岁，有劳动能力
    - 就业：有工作（employ为正值，或qg1=1）
    - 失业：劳动力中无工作的
    """
    # 筛选劳动年龄人口（16-65岁）
    working_age = group[(group['age'] >= 16) & (group['age'] <= 65)]

    if len(working_age) == 0:
        return 0, 0  # unemployment_rate, has_unemployment

    # 方法1：基于employ变量
    # 就业：employ = 1, 2, 3, 4 (有工作)
    # 失业：employ = 0 (从未工作过，但在劳动年龄内)
    # 不计入劳动力：employ = -8 (不适用，如学生、退休)

    # 排除不适用的情况
    labor_force = working_age[working_age['employ'].notna() & (working_age['employ'] >= 0)]

    if len(labor_force) == 0:
        return 0, 0

    # 有工作的人数
    employed = labor_force['employ'].isin([1, 2, 3, 4]).sum()

    # 失业人数（在劳动力中但无工作）
    unemployed = (labor_force['employ'] == 0).sum()

    labor_force_count = len(labor_force)

    # 失业率
    unemployment_rate = unemployed / labor_force_count if labor_force_count > 0 else 0

    # 是否有失业人员
    has_unemployment = 1 if unemployed > 0 else 0

    return unemployment_rate, has_unemployment

# 按家庭计算
print("\n  Calculating household unemployment rate...")
df_person_valid = df_person[df_person['fid22'].notna()].copy()

# 应用函数
unemployment_results = df_person_valid.groupby('fid22').apply(
    lambda g: pd.Series({
        'unemployment_rate': calc_unemployment_rate_corrected(g)[0],
        'has_unemployment': calc_unemployment_rate_corrected(g)[1]
    })
).reset_index()

print(f"\n  Unemployment statistics:")
print(f"    Mean unemployment rate: {unemployment_results['unemployment_rate'].mean()*100:.2f}%")
print(f"    Households with unemployment: {unemployment_results['has_unemployment'].mean()*100:.2f}%")
print(f"    Distribution of unemployment rate:")
print(unemployment_results['unemployment_rate'].describe())

# ============================================================
# 5. 另一种方法：使用qg1变量（目前是否有工作）
# ============================================================
print("\n[Step 5] Alternative calculation using qg1 variable...")

if 'qg1' in df_person.columns:
    def calc_unemployment_rate_qg1(group):
        """使用qg1变量计算失业率"""
        working_age = group[(group['age'] >= 16) & (group['age'] <= 65)]

        if len(working_age) == 0:
            return 0, 0

        # qg1 = 1 表示有工作
        # qg1 = 5 表示没有工作
        # qg1 = -8 表示不适用

        # 只统计有效回答的人
        valid = working_age[working_age['qg1'].isin([1, 5])]

        if len(valid) == 0:
            return 0, 0

        employed = (valid['qg1'] == 1).sum()
        labor_force_count = len(valid)

        unemployment_rate = 1 - (employed / labor_force_count) if labor_force_count > 0 else 0
        has_unemployment = 1 if (valid['qg1'] == 5).any() else 0

        return unemployment_rate, has_unemployment

    unemployment_results_qg1 = df_person_valid.groupby('fid22').apply(
        lambda g: pd.Series({
            'unemployment_rate_qg1': calc_unemployment_rate_qg1(g)[0],
            'has_unemployment_qg1': calc_unemployment_rate_qg1(g)[1]
        })
    ).reset_index()

    print(f"\n  Unemployment statistics (using qg1):")
    print(f"    Mean unemployment rate: {unemployment_results_qg1['unemployment_rate_qg1'].mean()*100:.2f}%")
    print(f"    Households with unemployment: {unemployment_results_qg1['has_unemployment_qg1'].mean()*100:.2f}%")

# ============================================================
# 6. 更新面板数据集
# ============================================================
print("\n[Step 6] Updating panel dataset with corrected unemployment variable...")

# 读取面板数据
panel = pd.read_csv(OUTPUT_PATH + "panel_dataset_final.csv")
print(f"  Panel data: {len(panel):,} households")

# 需要建立fid18到fid22的映射
df22_famecon = pd.read_stata(PATH_2022 + "cfps2022famecon_202410.dta", convert_categoricals=False)
fid_mapping = df22_famecon[['fid18', 'fid22']].dropna()
fid_mapping['fid18'] = fid_mapping['fid18'].astype(int)
fid_mapping['fid22'] = fid_mapping['fid22'].astype(int)

# 合并新的失业率数据
unemployment_results['fid22'] = unemployment_results['fid22'].astype(int)
unemployment_with_fid18 = fid_mapping.merge(unemployment_results, on='fid22', how='inner')

# 更新面板数据
panel_updated = panel.merge(
    unemployment_with_fid18[['fid18', 'unemployment_rate', 'has_unemployment']],
    on='fid18',
    how='left',
    suffixes=('', '_new')
)

# 用新值替换旧值
if 'unemployment_rate' in panel_updated.columns:
    panel_updated['unemployment_rate'] = panel_updated['unemployment_rate_new'].fillna(0)
    panel_updated.drop('unemployment_rate_new', axis=1, inplace=True)

if 'has_unemployment' in panel_updated.columns:
    panel_updated['has_unemployment'] = panel_updated['has_unemployment_new'].fillna(0)
    panel_updated.drop('has_unemployment_new', axis=1, inplace=True)

print(f"\n  Updated unemployment statistics in panel:")
print(f"    Mean unemployment rate: {panel_updated['unemployment_rate'].mean()*100:.2f}%")
print(f"    Households with unemployment: {panel_updated['has_unemployment'].mean()*100:.2f}%")
print(f"    Unemployment rate variance: {panel_updated['unemployment_rate'].var():.6f}")

# 保存更新后的数据
panel_updated.to_csv(OUTPUT_PATH + "panel_dataset_final.csv", index=False, encoding='utf-8-sig')
print(f"\n  Updated panel saved: panel_dataset_final.csv")

# 同时保存失业率变量的描述
unemployment_desc = pd.DataFrame({
    'variable': ['unemployment_rate', 'has_unemployment'],
    'description': ['家庭失业率（劳动年龄人口中失业比例）', '家庭是否有失业人员（0/1）'],
    'mean': [panel_updated['unemployment_rate'].mean(), panel_updated['has_unemployment'].mean()],
    'std': [panel_updated['unemployment_rate'].std(), panel_updated['has_unemployment'].std()],
    'min': [panel_updated['unemployment_rate'].min(), panel_updated['has_unemployment'].min()],
    'max': [panel_updated['unemployment_rate'].max(), panel_updated['has_unemployment'].max()]
})
unemployment_desc.to_csv(OUTPUT_PATH + "unemployment_variable_description.csv", index=False, encoding='utf-8-sig')

# ============================================================
# 7. 输出摘要
# ============================================================
print("\n" + "=" * 70)
print("Unemployment Variable Fix Complete!")
print("=" * 70)

print(f"\nSummary:")
print(f"  - Unemployment rate now has variance: {panel_updated['unemployment_rate'].var():.6f}")
print(f"  - Mean unemployment rate: {panel_updated['unemployment_rate'].mean()*100:.2f}%")
print(f"  - Households with unemployment: {panel_updated['has_unemployment'].sum():,} ({panel_updated['has_unemployment'].mean()*100:.2f}%)")

print("\n" + "=" * 70)
