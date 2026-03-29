"""
CFPS 2022 变量深度搜索
搜索健康、保险、冲击等变量
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "E:/工作区/全国大学生统计建模大赛/data/raw/CFPSdata/CFPS2022Stata/CFPS2022Stata_解密信息参见Instructions/"

print("=" * 60)
print("CFPS 2022 Variable Deep Search")
print("=" * 60)

# 读取数据
print("\nLoading data...")
df_person = pd.read_stata(DATA_PATH + "cfps2022person_202410.dta")
df_famecon = pd.read_stata(DATA_PATH + "cfps2022famecon_202410.dta")
df_famconf = pd.read_stata(DATA_PATH + "cfps2022famconf_202410.dta")

print(f"person: {df_person.shape}")
print(f"famecon: {df_famecon.shape}")
print(f"famconf: {df_famconf.shape}")

# ============================================================
# 搜索健康相关变量
# ============================================================
print("\n" + "=" * 60)
print("HEALTH VARIABLES")
print("=" * 60)

health_keywords = ['health', 'chronic', 'disease', 'medic', 'hosp', 'ill', 'sick',
                   'physic', 'body', 'diabetes', 'hypertension', 'cancer', 'heart',
                   'bmi', 'weight', 'height', 'mental', 'depress']

for kw in health_keywords:
    matches = [c for c in df_person.columns if kw.lower() in c.lower()]
    if matches:
        print(f"\n'{kw}': {matches[:10]}")

# 检查person表中以 qp 开头的变量（通常是健康模块）
qp_vars = [c for c in df_person.columns if c.startswith('qp')]
print(f"\nVariables starting with 'qp': {qp_vars[:30]}")

# 检查person表中以 qg 开头的变量（可能是健康）
qg_vars = [c for c in df_person.columns if c.startswith('qg')]
print(f"\nVariables starting with 'qg': {qg_vars[:30]}")

# 检查person表中以 qm 开头的变量（可能是医疗）
qm_vars = [c for c in df_person.columns if c.startswith('qm')]
print(f"\nVariables starting with 'qm': {qm_vars[:30]}")

# ============================================================
# 搜索保险/社保相关变量
# ============================================================
print("\n" + "=" * 60)
print("INSURANCE/SOCIAL SECURITY VARIABLES")
print("=" * 60)

insurance_keywords = ['insur', 'dibao', 'subsid', 'social', 'welf', 'guar', 'medicare',
                      'pension', 'retire']

for kw in insurance_keywords:
    # 在person表搜索
    matches_p = [c for c in df_person.columns if kw.lower() in c.lower()]
    if matches_p:
        print(f"\n'{kw}' in person: {matches_p[:10]}")

    # 在famecon表搜索
    matches_e = [c for c in df_famecon.columns if kw.lower() in c.lower()]
    if matches_e:
        print(f"'{kw}' in famecon: {matches_e[:10]}")

# 检查person表中以 qeb 开头的变量（可能是社保）
qeb_vars = [c for c in df_person.columns if c.startswith('qeb')]
print(f"\nVariables starting with 'qeb': {qeb_vars[:30]}")

# ============================================================
# 搜索冲击相关变量
# ============================================================
print("\n" + "=" * 60)
print("SHOCK/DISASTER VARIABLES")
print("=" * 60)

shock_keywords = ['disaster', 'shock', 'unemploy', 'flood', 'drought', 'earthquake',
                  'fire', 'accident', 'layoff', 'lose']

for kw in shock_keywords:
    matches = [c for c in df_person.columns if kw.lower() in c.lower()]
    if matches:
        print(f"\n'{kw}' in person: {matches[:10]}")
    matches_e = [c for c in df_famecon.columns if kw.lower() in c.lower()]
    if matches_e:
        print(f"'{kw}' in famecon: {matches_e[:10]}")

# ============================================================
# 查看famecon表中的支出细项
# ============================================================
print("\n" + "=" * 60)
print("EXPENSE VARIABLES (famecon)")
print("=" * 60)

expense_vars = [c for c in df_famecon.columns if 'exp' in c.lower() or 'cost' in c.lower() or 'pay' in c.lower()]
print(f"Expense-related variables: {expense_vars}")

# 查看famecon表中所有变量
print("\n" + "=" * 60)
print("ALL FAMECON VARIABLES (sorted)")
print("=" * 60)
for v in sorted(df_famecon.columns):
    print(v)

# ============================================================
# 查看famconf表中的家庭结构变量
# ============================================================
print("\n" + "=" * 60)
print("FAMILY STRUCTURE VARIABLES (famconf)")
print("=" * 60)

for v in sorted(df_famconf.columns):
    print(v)

# ============================================================
# 查看person表中的特定变量详情
# ============================================================
print("\n" + "=" * 60)
print("SPECIFIC VARIABLE DETAILS")
print("=" * 60)

# 查看employ变量的详细信息
if 'employ' in df_person.columns:
    print("\nemploy variable:")
    print(df_person['employ'].value_counts())

# 查看pension变量
if 'pension' in df_person.columns:
    print("\npension variable:")
    print(df_person['pension'].value_counts())

# 查看minzu变量
if 'minzu' in df_person.columns:
    print("\nminzu variable:")
    print(df_person['minzu'].value_counts())

print("\n" + "=" * 60)
print("Search completed!")
print("=" * 60)
