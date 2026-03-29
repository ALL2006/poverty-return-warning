"""
CFPS 2022 数据探索与变量提取
=============================
目的：探索CFPS 2022数据结构，识别研究所需变量
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 数据路径
DATA_PATH = "E:/工作区/全国大学生统计建模大赛/data/raw/CFPSdata/CFPS2022Stata/CFPS2022Stata_解密信息参见Instructions/"
OUTPUT_DIR = "E:/工作区/全国大学生统计建模大赛/output/"

print("=" * 60)
print("CFPS 2022 Data Exploration")
print("=" * 60)

# ============================================================
# 1. 读取数据文件
# ============================================================
print("\n[1. Loading Data Files]")

# 读取三个核心数据表
print("Loading person data...")
df_person = pd.read_stata(DATA_PATH + "cfps2022person_202410.dta")
print(f"  person: {df_person.shape[0]:,} rows x {df_person.shape[1]:,} cols")

print("Loading famconf data...")
df_famconf = pd.read_stata(DATA_PATH + "cfps2022famconf_202410.dta")
print(f"  famconf: {df_famconf.shape[0]:,} rows x {df_famconf.shape[1]:,} cols")

print("Loading famecon data...")
df_famecon = pd.read_stata(DATA_PATH + "cfps2022famecon_202410.dta")
print(f"  famecon: {df_famecon.shape[0]:,} rows x {df_famecon.shape[1]:,} cols")

# ============================================================
# 2. 搜索关键变量
# ============================================================
print("\n[2. Searching Key Variables]")

def search_and_show(df, keywords, table_name):
    """搜索并显示变量"""
    print(f"\n--- {table_name} Table ---")
    for keyword in keywords:
        matches = [col for col in df.columns if keyword.lower() in col.lower()]
        if matches:
            print(f"\n'{keyword}' ({len(matches)} matches):")
            for m in matches[:15]:
                print(f"  - {m}")
            if len(matches) > 15:
                print(f"  ... and {len(matches)-15} more")

# 在famecon表中搜索经济变量
search_and_show(df_famecon,
    ['income', 'inc', 'asset', 'debt', 'transfer', 'expense', 'consump', 'subsidy'],
    "FAMECON (Economic)")

# 在person表中搜索个体变量
search_and_show(df_person,
    ['health', 'chronic', 'disease', 'medical', 'hospital', 'ill'],
    "PERSON (Health)")

search_and_show(df_person,
    ['educ', 'school', 'eduy'],
    "PERSON (Education)")

search_and_show(df_person,
    ['insurance', 'medical', 'pension', 'dibao', 'social'],
    "PERSON (Insurance)")

search_and_show(df_person,
    ['employ', 'work', 'job', 'unemploy'],
    "PERSON (Employment)")

search_and_show(df_person,
    ['age', 'gender', 'urban', 'rural', 'province', 'minzu', 'ethnic'],
    "PERSON (Demographics)")

# 在famconf表中搜索家庭结构变量
search_and_show(df_famconf,
    ['family', 'member', 'hh_size', 'labor', 'child', 'elder'],
    "FAMCONF (Family Structure)")

# ============================================================
# 3. 详细查看核心变量
# ============================================================
print("\n[3. Core Variables Details]")

def show_var_stats(df, var_name, table_name=""):
    """显示变量的统计信息"""
    if var_name in df.columns:
        col = df[var_name]
        print(f"\n{var_name} ({table_name}):")
        print(f"  Type: {col.dtype}")
        print(f"  Non-null: {col.notna().sum():,} / {len(col):,}")
        print(f"  Missing: {col.isna().sum() / len(col) * 100:.1f}%")
        if col.dtype in ['int64', 'float64', 'int32', 'float32']:
            print(f"  Mean: {col.mean():.2f}, Std: {col.std():.2f}")
            print(f"  Min: {col.min():.2f}, Max: {col.max():.2f}")
        else:
            vals = col.dropna().unique()[:5]
            print(f"  Sample values: {list(vals)}")
        return True
    return False

# 核心经济变量
print("\n=== Economic Variables (famecon) ===")
core_econ_vars = ['fincome1', 'fincome1_per', 'total_asset', 'houseasset_net',
                  'nonhousing_debts', 'house_debts', 'ftransfer_1', 'expense']
for var in core_econ_vars:
    show_var_stats(df_famecon, var, "famecon")

# 核心个体变量
print("\n=== Individual Variables (person) ===")
core_person_vars = ['pid', 'fid', 'age', 'gender', 'urban22', 'province',
                    'cfps2022eduy', 'cfps2022edu', 'employ',
                    'pension']
for var in core_person_vars:
    found = show_var_stats(df_person, var, "person")
    if not found:
        # 尝试模糊匹配
        matches = [c for c in df_person.columns if var.lower() in c.lower()]
        if matches:
            print(f"\n{var}: NOT FOUND, but found: {matches[:3]}")

# 健康相关变量
print("\n=== Health Variables (person) ===")
health_vars = [c for c in df_person.columns if 'health' in c.lower() or 'chronic' in c.lower()]
print(f"Health-related variables: {health_vars[:10]}")
for var in health_vars[:5]:
    show_var_stats(df_person, var, "person")

# ============================================================
# 4. 城乡分布
# ============================================================
print("\n[4. Urban/Rural Distribution]")

if 'urban22' in df_person.columns:
    print("\nUrban/Rural distribution (urban22):")
    print(df_person['urban22'].value_counts())

if 'urban22' in df_famecon.columns:
    print("\nUrban/Rural in famecon:")
    print(df_famecon['urban22'].value_counts())

# ============================================================
# 5. 导出变量映射表
# ============================================================
print("\n[5. Creating Variable Mapping]")

# 根据探索结果，创建变量映射表
variable_mapping = {
    "目标变量": {
        "income": ["fincome1_per", "famecon", "家庭人均收入"],
        "income_stability": ["需跨年计算", "-", "收入波动（需2018/2020数据）"],
        "debt_ratio": ["需计算: debts/income", "-", "负债率"],
        "asset_value": ["total_asset", "famecon", "家庭总资产"],
        "transfer_income": ["ftransfer_1", "famecon", "转移性收入"],
    },
    "人力资本": {
        "labor_num": ["需从famconf计算", "-", "劳动力数量"],
        "avg_education": ["需从person聚合", "-", "平均教育年限"],
        "health_status": ["待确认具体变量", "person", "健康状况"],
        "chronic_disease": ["待确认具体变量", "person", "慢性病"],
        "medical_expense": ["expense中医疗部分", "famecon", "医疗支出"],
    },
    "社会支持": {
        "medical_insurance": ["待确认", "person", "医保"],
        "pension_insurance": ["pension", "person", "养老保险"],
        "dibao": ["待确认", "person/famecon", "低保"],
        "social_capital": ["待确认", "-", "社会资本"],
    },
    "外部冲击": {
        "disaster_affected": ["待确认", "-", "灾害影响"],
        "unemployment": ["employ状态", "person", "失业"],
        "education_burden": ["需计算", "-", "教育负担"],
    },
    "控制变量": {
        "province": ["province", "person", "省份"],
        "year": ["2022", "-", "年份"],
        "household_size": ["待从famconf确认", "-", "家庭规模"],
        "minority": ["minzu相关", "person", "少数民族"],
    }
}

# 保存映射表
import json
with open(OUTPUT_DIR + "variable_mapping.json", "w", encoding="utf-8") as f:
    json.dump(variable_mapping, f, ensure_ascii=False, indent=2)

print(f"\nVariable mapping saved to: {OUTPUT_DIR}variable_mapping.json")

# ============================================================
# 6. 导出所有变量名
# ============================================================
print("\n[6. Exporting Variable Lists]")

with open(OUTPUT_DIR + "cfps2022_all_variables.txt", "w", encoding="utf-8") as f:
    f.write("CFPS 2022 Variable Lists\n")
    f.write("=" * 60 + "\n\n")

    f.write("PERSON TABLE VARIABLES:\n")
    f.write("-" * 40 + "\n")
    for col in sorted(df_person.columns):
        f.write(f"{col}\n")

    f.write("\n\nFAMCONF TABLE VARIABLES:\n")
    f.write("-" * 40 + "\n")
    for col in sorted(df_famconf.columns):
        f.write(f"{col}\n")

    f.write("\n\nFAMECON TABLE VARIABLES:\n")
    f.write("-" * 40 + "\n")
    for col in sorted(df_famecon.columns):
        f.write(f"{col}\n")

print(f"All variables saved to: {OUTPUT_DIR}cfps2022_all_variables.txt")

print("\n" + "=" * 60)
print("Data exploration completed!")
print("=" * 60)
