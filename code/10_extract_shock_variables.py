# -*- coding: utf-8 -*-
"""
提取外部冲击变量（改进版）
==================
从CFPS数据提取失业、教育负担等外部冲击变量
改进：修复失业率变量（区分务农与失业）、健康冲击变量（更严格定义）

作者：研究团队
日期：2026-03-25
更新：2026-03-25（质量改进版）
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
PATH_2022 = BASE_PATH + "data/raw/CFPSdata/CFPS2022Stata/CFPS2022Stata_解密信息参见Instructions/"
OUTPUT_PATH = BASE_PATH + "data/processed/"

print("=" * 70)
print("Extracting External Shock Variables")
print("=" * 70)

# ============================================================
# 1. 读取数据
# ============================================================
print("\n[Step 1] Loading data...")

df_person = pd.read_stata(PATH_2022 + "cfps2022person_202410.dta", convert_categoricals=False)
df_famconf = pd.read_stata(PATH_2022 + "cfps2022famconf_202410.dta", convert_categoricals=False)

print(f"  Person: {df_person.shape[0]:,} individuals")
print(f"  Famconf: {df_famconf.shape[0]:,} records")

# ============================================================
# 2. 提取失业变量（改进版）
# ============================================================
print("\n[Step 2] Extracting unemployment variable (IMPROVED)...")

# employ编码（CFPS 2022）：
# 1 = 雇主/雇员（有工作）
# 2 = 自雇/自由职业（有工作）
# 3 = 务农（有工作，农村常态）
# 0 = 从未工作过（不等于失业！可能是全职家务、残疾等）
# -1 = 不适用
# -8 = 不适用（可能是学生、老人等）
# -10 = 缺失

# 【改进】问题分析：
# 原定义将employ=0（从未工作）视为失业，但这在农村不合理
# 农村大量家庭主妇、留守老人employ=0，但不是经济学意义上的"失业"
#
# 【改进方案】：
# 1. 劳动参与率：真正参与劳动的人数/劳动年龄人口
# 2. 非就业依赖度：无工资收入成员占比（更反映返贫风险）

print("  [IMPROVED] Using labor participation rate instead of unemployment rate...")

def calc_labor_participation(group):
    """【改进】计算家庭劳动参与率"""
    # 筛选劳动年龄人口（16-65岁）
    working_age = group[(group['age'] >= 16) & (group['age'] <= 65)]
    working_age_count = len(working_age)

    if working_age_count == 0:
        return 0.5  # 无劳动年龄人口，返回中位数

    # 有工资收入的人数（employ=1或2，排除务农）
    # 这更能反映家庭的工资性收入能力
    wage_employed = working_age['employ'].isin([1, 2]).sum()

    # 劳动参与率
    participation_rate = wage_employed / working_age_count
    return participation_rate

def calc_non_wage_dependency(group):
    """【新增】计算非工资依赖度：无工资收入成员占比"""
    total = len(group)
    if total == 0:
        return 0

    # 有工资收入的成员（employ=1或2）
    wage_earners = group['employ'].isin([1, 2]).sum()

    # 非工资依赖度
    dependency = 1 - (wage_earners / total)
    return dependency

# 按家庭计算
df_person_valid = df_person[df_person['fid22'].notna()].copy()

labor_participation = df_person_valid.groupby('fid22').apply(calc_labor_participation).reset_index()
labor_participation.columns = ['fid22', 'labor_participation_rate']

non_wage_dep = df_person_valid.groupby('fid22').apply(calc_non_wage_dependency).reset_index()
non_wage_dep.columns = ['fid22', 'non_wage_dependency']

print(f"  Labor participation rate: mean={labor_participation['labor_participation_rate'].mean()*100:.1f}%")
print(f"  Non-wage dependency: mean={non_wage_dep['non_wage_dependency'].mean()*100:.1f}%")

# 【保留】原失业率变量（但标记为低区分度，用于稳健性检验）
def calc_unemployment_rate(group):
    """【原定义-保留】计算家庭失业率"""
    working_age = group[(group['age'] >= 16) & (group['age'] <= 65)]
    if len(working_age) == 0:
        return 0
    employed = working_age['employ'].isin([1, 2, 3]).sum()  # 【修正】加入2
    labor_force = working_age[working_age['employ'].notna() & (working_age['employ'] >= 0)]
    labor_force_count = len(labor_force)
    if labor_force_count == 0:
        return 0
    return 1 - (employed / labor_force_count)

unemployment_by_hh = df_person_valid.groupby('fid22').apply(calc_unemployment_rate).reset_index()
unemployment_by_hh.columns = ['fid22', 'unemployment_rate']

# 同时创建二分类变量
def has_unemployed(group):
    """【改进】家庭是否有真正的失业人员"""
    working_age = group[(group['age'] >= 16) & (group['age'] <= 65)]
    # 【改进】employ=0 且 age<60（排除退休年龄）
    working_age_active = working_age[working_age['age'] < 60]
    has_unemploy = (working_age_active['employ'] == 0).any()
    return int(has_unemploy)

has_unemploy_by_hh = df_person_valid.groupby('fid22').apply(has_unemployed).reset_index()
has_unemploy_by_hh.columns = ['fid22', 'has_unemployment']

print(f"  Unemployment rate (original): mean={unemployment_by_hh['unemployment_rate'].mean()*100:.1f}%")
print(f"  Has unemployment: {has_unemploy_by_hh['has_unemployment'].mean()*100:.1f}% of households")

# ============================================================
# 3. 提取教育负担变量
# ============================================================
print("\n[Step 3] Extracting education burden variable...")

# 方法1：学龄人口比例（6-22岁）
def calc_school_age_ratio(group):
    """计算学龄人口比例"""
    total = len(group)
    if total == 0:
        return 0
    school_age = group[(group['age'] >= 6) & (group['age'] <= 22)]
    return len(school_age) / total

school_age_ratio = df_person_valid.groupby('fid22').apply(calc_school_age_ratio).reset_index()
school_age_ratio.columns = ['fid22', 'school_age_ratio']

print(f"  School-age ratio: mean={school_age_ratio['school_age_ratio'].mean()*100:.1f}%")

# 方法2：在校学生比例
def calc_in_school_ratio(group):
    """计算在校学生比例"""
    if 'school' not in group.columns:
        return 0
    # school变量：正值表示在校状态
    in_school = group[group['school'] > 0]
    total = len(group[group['school'].notna() & (group['school'] >= 0)])
    if total == 0:
        return 0
    return len(in_school) / total

in_school_ratio = df_person_valid.groupby('fid22').apply(calc_in_school_ratio).reset_index()
in_school_ratio.columns = ['fid22', 'in_school_ratio']

print(f"  In-school ratio: mean={in_school_ratio['in_school_ratio'].mean()*100:.1f}%")

# 方法3：教育负担（学龄人口数 / 家庭总收入）
# 需要与famecon数据合并后计算

# ============================================================
# 4. 提取健康冲击变量（改进版 - 更严格定义）
# ============================================================
print("\n[Step 4] Extracting health shock variable (IMPROVED)...")

# 【原问题】：原定义（有慢性病 OR 自评健康差）覆盖74.7%家庭，过于宽松
# 【改进方案】：采用更严格的"重大健康冲击"定义

def has_health_shock(group):
    """【原定义-保留】家庭是否有健康冲击（宽松定义）"""
    has_chronic = 0
    if 'qp301' in group.columns:
        has_chronic = (group['qp301'] == 1).any()
    poor_health = 0
    if 'qp201' in group.columns:
        poor_health = (group['qp201'] <= 2).any()
    return int(has_chronic or poor_health)

def has_severe_health_shock(group):
    """【改进】家庭是否有重大健康冲击（严格定义）

    定义标准（满足任一）：
    1. 有慢性病 + 自评健康最差（=1）
    2. 过去一年住院治疗（如有该变量）
    3. 因健康原因无法工作（如有该变量）
    """
    shock_score = 0

    # 条件1：有慢性病 + 自评健康最差
    has_chronic = False
    if 'qp301' in group.columns:
        has_chronic = (group['qp301'] == 1).any()

    has_poor_health = False
    if 'qp201' in group.columns:
        has_poor_health = (group['qp201'] == 1).any()  # 最严格：=1（非常差）

    if has_chronic and has_poor_health:
        shock_score = 1

    # 条件2：检查住院变量（如果存在）
    # CFPS中可能有 qp5 或类似变量表示住院
    if 'qp5' in group.columns:
        hospitalized = (group['qp5'] == 1).any()
        if hospitalized:
            shock_score = 1

    # 条件3：因健康原因无法工作
    # 检查 employ=-1（不适用，可能是健康原因）
    if 'employ' in group.columns:
        working_age = group[(group['age'] >= 16) & (group['age'] <= 60)]
        health_not_work = (working_age['employ'] < 0).all()  # 劳动年龄全部不工作
        if health_not_work and len(working_age) > 0:
            shock_score = 1

    return shock_score

def calc_health_shock_index(group):
    """【新增】健康冲击指数（连续变量，0-1）

    综合多个健康指标，值越高表示健康冲击越严重
    """
    scores = []

    # 1. 慢性病患病率
    if 'qp301' in group.columns:
        chronic_rate = (group['qp301'] == 1).mean()
        scores.append(chronic_rate)

    # 2. 自评健康差的比例（<=2）
    if 'qp201' in group.columns:
        poor_health_rate = (group['qp201'] <= 2).mean()
        scores.append(poor_health_rate)

    # 3. 平均健康评分（归一化）
    if 'qp201' in group.columns:
        avg_health = group['qp201'].mean()
        # qp201: 1=很差, 5=很好，转换为冲击指数
        health_shock = (5 - avg_health) / 4  # 越大表示冲击越大
        scores.append(health_shock)

    if len(scores) > 0:
        return np.mean(scores)
    return 0

# 计算三种健康冲击变量
health_shock = df_person_valid.groupby('fid22').apply(has_health_shock).reset_index()
health_shock.columns = ['fid22', 'has_health_shock']

health_shock_severe = df_person_valid.groupby('fid22').apply(has_severe_health_shock).reset_index()
health_shock_severe.columns = ['fid22', 'has_severe_health_shock']

health_shock_index = df_person_valid.groupby('fid22').apply(calc_health_shock_index).reset_index()
health_shock_index.columns = ['fid22', 'health_shock_index']

print(f"  Has health shock (original, loose): {health_shock['has_health_shock'].mean()*100:.1f}% of households")
print(f"  Has severe health shock (IMPROVED, strict): {health_shock_severe['has_severe_health_shock'].mean()*100:.1f}% of households")
print(f"  Health shock index: mean={health_shock_index['health_shock_index'].mean():.3f}")

# ============================================================
# 5. 合并所有冲击变量（改进版）
# ============================================================
print("\n[Step 5] Merging shock variables (IMPROVED)...")

shock_vars = unemployment_by_hh.merge(has_unemploy_by_hh, on='fid22', how='outer')
shock_vars = shock_vars.merge(labor_participation, on='fid22', how='outer')  # 【新增】
shock_vars = shock_vars.merge(non_wage_dep, on='fid22', how='outer')  # 【新增】
shock_vars = shock_vars.merge(school_age_ratio, on='fid22', how='outer')
shock_vars = shock_vars.merge(in_school_ratio, on='fid22', how='outer')
shock_vars = shock_vars.merge(health_shock, on='fid22', how='outer')
shock_vars = shock_vars.merge(health_shock_severe, on='fid22', how='outer')  # 【新增】
shock_vars = shock_vars.merge(health_shock_index, on='fid22', how='outer')  # 【新增】

print(f"  Merged shock variables: {len(shock_vars):,} households")
print(f"  Variables: {shock_vars.columns.tolist()}")

# 填充缺失值
shock_vars = shock_vars.fillna(0)

# ============================================================
# 6. 保存冲击变量
# ============================================================
print("\n[Step 6] Saving shock variables...")

output_file = OUTPUT_PATH + "shock_variables_2022.csv"
shock_vars.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  Saved: {output_file}")

# ============================================================
# 7. 更新面板数据集（改进版）
# ============================================================
print("\n[Step 7] Updating panel dataset (IMPROVED)...")

# 读取面板数据
panel = pd.read_csv(OUTPUT_PATH + "panel_dataset_2018_2022.csv")
print(f"  Panel data: {len(panel):,} households")
print(f"  Panel columns: {panel.columns.tolist()}")

# 需要建立fid18到fid22的映射
df22_famecon = pd.read_stata(PATH_2022 + "cfps2022famecon_202410.dta", convert_categoricals=False)
fid_mapping = df22_famecon[['fid18', 'fid22']].dropna()
fid_mapping['fid18'] = fid_mapping['fid18'].astype(int)
fid_mapping['fid22'] = fid_mapping['fid22'].astype(int)
print(f"  FID mapping: {len(fid_mapping):,} records")

# 将shock_vars通过fid22合并到映射表
shock_vars['fid22'] = shock_vars['fid22'].astype(int)
shock_with_fid18 = fid_mapping.merge(shock_vars, on='fid22', how='inner')
print(f"  Shock vars with fid18: {len(shock_with_fid18):,} records")

# 【改进】合并更多变量到面板数据
merge_cols = ['fid18', 'unemployment_rate', 'has_unemployment',
              'labor_participation_rate', 'non_wage_dependency',  # 【新增】
              'school_age_ratio', 'in_school_ratio',
              'has_health_shock', 'has_severe_health_shock', 'health_shock_index']  # 【新增】

panel_updated = panel.merge(shock_with_fid18[merge_cols], on='fid18', how='left')

# 填充缺失值
for col in merge_cols[1:]:  # 排除fid18
    if col in panel_updated.columns:
        panel_updated[col] = panel_updated[col].fillna(0)

print(f"  Updated panel: {panel_updated.shape[1]} variables")

# 保存更新后的面板数据
panel_updated.to_csv(OUTPUT_PATH + "panel_dataset_2018_2022.csv", index=False, encoding='utf-8-sig')
print(f"  Updated panel saved")

# ============================================================
# 8. 输出摘要（改进版）
# ============================================================
print("\n" + "=" * 70)
print("External Shock Variables Extraction Complete (IMPROVED)!")
print("=" * 70)

print("\n【改进说明】")
print("  1. 失业率变量：原定义（从未工作=失业）在农村不合理，改为劳动参与率")
print("  2. 健康冲击：原定义过宽（74.7%），新增严格定义（重大健康冲击）")

print("\n【新增变量】")
print(f"  labor_participation_rate: mean={panel_updated['labor_participation_rate'].mean()*100:.1f}%")
print(f"  non_wage_dependency: mean={panel_updated['non_wage_dependency'].mean()*100:.1f}%")
print(f"  has_severe_health_shock: {panel_updated['has_severe_health_shock'].mean()*100:.1f}% of households")
print(f"  health_shock_index: mean={panel_updated['health_shock_index'].mean():.3f}")

print("\n【保留变量（用于对比）】")
print(f"  unemployment_rate (original): mean={panel_updated['unemployment_rate'].mean()*100:.1f}%")
print(f"  has_unemployment: {panel_updated['has_unemployment'].mean()*100:.1f}% of households")
print(f"  has_health_shock (original, loose): {panel_updated['has_health_shock'].mean()*100:.1f}% of households")

print("\n【其他变量】")
print(f"  school_age_ratio: mean={panel_updated['school_age_ratio'].mean()*100:.1f}%")
print(f"  in_school_ratio: mean={panel_updated['in_school_ratio'].mean()*100:.1f}%")

print("\n" + "=" * 70)
print("【建议】后续建模中使用：")
print("  - labor_participation_rate 替代 unemployment_rate")
print("  - has_severe_health_shock 替代 has_health_shock")
print("=" * 70)
