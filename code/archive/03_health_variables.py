"""
CFPS 2022 健康变量探索
深入查看健康模块的变量内容
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "E:/工作区/全国大学生统计建模大赛/data/raw/CFPSdata/CFPS2022Stata/CFPS2022Stata_解密信息参见Instructions/"

print("=" * 60)
print("CFPS 2022 Health Variables Exploration")
print("=" * 60)

# 读取数据
print("\nLoading person data...")
df_person = pd.read_stata(DATA_PATH + "cfps2022person_202410.dta")

# ============================================================
# 查看qp开头的变量（健康模块）
# ============================================================
print("\n" + "=" * 60)
print("QP VARIABLES (Health Module)")
print("=" * 60)

qp_vars = [c for c in df_person.columns if c.startswith('qp')]
print(f"Total qp variables: {len(qp_vars)}")
print(f"Variables: {qp_vars}")

# 查看几个核心qp变量的分布
for var in qp_vars[:15]:
    print(f"\n{var}:")
    print(f"  Values: {df_person[var].value_counts().head(5).to_dict()}")

# ============================================================
# 查看qm开头的变量（医疗模块）
# ============================================================
print("\n" + "=" * 60)
print("QM VARIABLES (Medical Module)")
print("=" * 60)

qm_vars = [c for c in df_person.columns if c.startswith('qm')]
print(f"Total qm variables: {len(qm_vars)}")
print(f"Variables: {qm_vars}")

for var in qm_vars[:15]:
    print(f"\n{var}:")
    print(f"  Values: {df_person[var].value_counts().head(5).to_dict()}")

# ============================================================
# 查看cesd相关变量（抑郁量表）
# ============================================================
print("\n" + "=" * 60)
print("CESD VARIABLES (Depression)")
print("=" * 60)

cesd_vars = [c for c in df_person.columns if 'cesd' in c.lower()]
print(f"CESD variables: {cesd_vars}")

for var in cesd_vars:
    print(f"\n{var}:")
    print(f"  Type: {df_person[var].dtype}")
    print(f"  Non-null: {df_person[var].notna().sum()}")
    if df_person[var].dtype in ['int64', 'float64']:
        print(f"  Mean: {df_person[var].mean():.2f}")
    print(f"  Values: {df_person[var].value_counts().head(5).to_dict()}")

# ============================================================
# 查看与自评健康相关的变量
# ============================================================
print("\n" + "=" * 60)
print("SELF-RATED HEALTH VARIABLES")
print("=" * 60)

# 常见的自评健康变量名
health_candidates = ['health', 'qp1', 'qp101', 'qp2', 'qp201', 'qp3', 'qp301', 'self_health']

for var in health_candidates:
    if var in df_person.columns:
        print(f"\n{var}:")
        print(f"  Values: {df_person[var].value_counts().to_dict()}")

# ============================================================
# 查看慢性病相关变量
# ============================================================
print("\n" + "=" * 60)
print("CHRONIC DISEASE VARIABLES")
print("=" * 60)

# 搜索可能包含慢性病信息的变量
chronic_candidates = [c for c in df_person.columns
                      if 'chronic' in c.lower() or 'disease' in c.lower()
                      or 'diabet' in c.lower() or 'hyper' in c.lower()
                      or 'heart' in c.lower()]

print(f"Chronic disease candidates: {chronic_candidates}")

# qp6系列通常是慢性病诊断
qp6_vars = [c for c in df_person.columns if c.startswith('qp6')]
print(f"\nQP6 variables (likely chronic diseases): {qp6_vars}")

for var in qp6_vars[:10]:
    print(f"\n{var}:")
    print(f"  Values: {df_person[var].value_counts().head(3).to_dict()}")

# ============================================================
# 查看医疗保险相关变量
# ============================================================
print("\n" + "=" * 60)
print("MEDICAL INSURANCE VARIABLES")
print("=" * 60)

# 在person表中搜索
mi_candidates = [c for c in df_person.columns
                 if 'med' in c.lower() and 'insur' in c.lower()]

print(f"Medical insurance candidates in person: {mi_candidates}")

# 查看ml开头的变量（可能是医疗/保险）
ml_vars = [c for c in df_person.columns if c.startswith('ml')]
print(f"\nML variables: {ml_vars[:20]}")

# 查看mr开头的变量
mr_vars = [c for c in df_person.columns if c.startswith('mr')]
print(f"\nMR variables: {mr_vars[:20]}")

# ============================================================
# 查看低保相关变量
# ============================================================
print("\n" + "=" * 60)
print("DIBAO (MINIMUM LIVING) VARIABLES")
print("=" * 60)

# 在person表中搜索
dibao_candidates = [c for c in df_person.columns
                    if 'dibao' in c.lower() or '低保' in c.lower()
                    or 'subsid' in c.lower()]

print(f"Dibao candidates: {dibao_candidates}")

# 在famecon表中搜索
df_famecon = pd.read_stata(DATA_PATH + "cfps2022famecon_202410.dta")

dibao_famecon = [c for c in df_famecon.columns
                 if 'dibao' in c.lower() or '低保' in c.lower()
                 or 'subsid' in c.lower() or 'welf' in c.lower()]

print(f"Dibao candidates in famecon: {dibao_famecon}")

# 查看epwelf变量
if 'epwelf' in df_famecon.columns:
    print(f"\nepwelf (welfare) variable:")
    print(f"  Values: {df_famecon['epwelf'].value_counts().head(10).to_dict()}")

# ============================================================
# 查看famecon中的支出细项
# ============================================================
print("\n" + "=" * 60)
print("EXPENSE BREAKDOWN (famecon)")
print("=" * 60)

expense_vars = ['med', 'food', 'dress', 'house', 'daily', 'other']
for var in expense_vars:
    if var in df_famecon.columns:
        print(f"\n{var}:")
        print(f"  Type: {df_famecon[var].dtype}")
        print(f"  Non-null: {df_famecon[var].notna().sum()}")
        print(f"  Mean: {df_famecon[var].mean():.2f}")

print("\n" + "=" * 60)
print("Health exploration completed!")
print("=" * 60)
