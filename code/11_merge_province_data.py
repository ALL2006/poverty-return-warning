# -*- coding: utf-8 -*-
"""
合并省级宏观数据
==================
将省级GDP、收入、低保标准数据合并到面板数据集
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
RAW_PATH = BASE_PATH + "data/raw/"
OUTPUT_PATH = BASE_PATH + "data/processed/"

print("=" * 70)
print("Merging Provincial Macro Data")
print("=" * 70)

# ============================================================
# 1. 读取省级数据
# ============================================================
print("\n[Step 1] Loading provincial data...")

# GDP数据
df_gdp = pd.read_csv(RAW_PATH + "province_gdp_2022.csv")
print(f"  GDP data: {len(df_gdp)} provinces")

# 收入数据
df_income = pd.read_csv(RAW_PATH + "province_rural_income_2022.csv")
print(f"  Income data: {len(df_income)} provinces")

# 低保标准数据
df_dibao = pd.read_csv(RAW_PATH + "province_dibao_standard_2022.csv")
print(f"  Dibao data: {len(df_dibao)} records")

# ============================================================
# 2. 处理省级数据
# ============================================================
print("\n[Step 2] Processing provincial data...")

# 获取列名（处理编码问题）
gdp_cols = df_gdp.columns.tolist()
income_cols = df_income.columns.tolist()
dibao_cols = df_dibao.columns.tolist()

# 重命名GDP列
df_gdp = df_gdp.rename(columns={
    gdp_cols[0]: '省份',
    gdp_cols[1]: 'province_gdp'
})

# 重命名收入列
df_income = df_income.rename(columns={
    income_cols[0]: '省份',
    income_cols[1]: 'province_rural_income',
    income_cols[2]: 'province_urban_income',
    income_cols[3]: 'province_income_ratio',
    income_cols[4]: 'province_avg_income'
})

# 重命名低保列并转换数值
df_dibao = df_dibao.rename(columns={
    dibao_cols[0]: '省份',
    dibao_cols[1]: 'province_urban_dibao',
    dibao_cols[2]: 'province_rural_dibao'
})
df_dibao['province_urban_dibao'] = pd.to_numeric(df_dibao['province_urban_dibao'], errors='coerce')
df_dibao['province_rural_dibao'] = pd.to_numeric(df_dibao['province_rural_dibao'], errors='coerce')

# 处理低保数据中的分档情况
def clean_province_name(name):
    """清理省份名称"""
    if '-' in str(name):
        return name.split('-')[0]
    return name

df_dibao['省份'] = df_dibao['省份'].apply(clean_province_name)

# 对同一省份的低保标准取平均
dibao_agg = df_dibao.groupby('省份').agg({
    'province_urban_dibao': 'mean',
    'province_rural_dibao': 'mean'
}).reset_index()

print(f"  Dibao aggregated: {len(dibao_agg)} provinces")

# 合并GDP和收入数据
df_province = df_gdp.merge(df_income[['省份', 'province_rural_income', 'province_urban_income',
                                       'province_income_ratio', 'province_avg_income']],
                           on='省份', how='left')

# 合并低保数据
df_province = df_province.merge(dibao_agg, on='省份', how='left')

print(f"  Provincial data merged: {len(df_province)} provinces")
print(f"  Columns: {df_province.columns.tolist()}")

# ============================================================
# 3. 建立省份代码映射
# ============================================================
print("\n[Step 3] Creating province code mapping...")

# CFPS省份代码到省份名称的映射
province_code_map = {
    11: '北京市', 12: '天津市', 13: '河北省', 14: '山西省', 15: '内蒙古自治区',
    21: '辽宁省', 22: '吉林省', 23: '黑龙江省',
    31: '上海市', 32: '江苏省', 33: '浙江省', 34: '安徽省', 35: '福建省', 36: '江西省', 37: '山东省',
    41: '河南省', 42: '湖北省', 43: '湖南省', 44: '广东省', 45: '广西壮族自治区', 46: '海南省',
    50: '重庆市', 51: '四川省', 52: '贵州省', 53: '云南省', 54: '西藏自治区',
    61: '陕西省', 62: '甘肃省', 63: '青海省', 64: '宁夏回族自治区', 65: '新疆维吾尔自治区'
}

# 创建映射DataFrame
mapping_df = pd.DataFrame([
    {'province_code': code, '省份': name}
    for code, name in province_code_map.items()
])

# 合并到省级数据
df_province = df_province.merge(mapping_df, on='省份', how='left')
df_province['province'] = df_province['province_code']

print(f"  Province code mapping: {df_province['province'].notna().sum()} matched")

# ============================================================
# 4. 读取面板数据并合并
# ============================================================
print("\n[Step 4] Merging with panel data...")

# 读取面板数据
panel = pd.read_csv(OUTPUT_PATH + "panel_dataset_2018_2022.csv")
print(f"  Panel data: {len(panel):,} households, {panel.shape[1]} variables")

# 查看面板中的省份分布
print(f"\n  Province code distribution in panel:")
print(panel['province'].value_counts().head(10))

# 准备省级变量
province_vars = ['province', 'province_gdp', 'province_rural_income', 'province_urban_income',
                 'province_income_ratio', 'province_avg_income', 'province_urban_dibao', 'province_rural_dibao']

# 合并
panel_with_province = panel.merge(df_province[province_vars], on='province', how='left')

print(f"\n  After merge: {panel_with_province.shape[1]} variables")

# 检查匹配情况
matched = panel_with_province['province_gdp'].notna().sum()
print(f"  Matched: {matched:,} / {len(panel):,} ({matched/len(panel)*100:.1f}%)")

# ============================================================
# 5. 处理缺失值
# ============================================================
print("\n[Step 5] Handling missing values...")

# 对省级变量填充中位数（用于未匹配的样本）
province_numeric_vars = ['province_gdp', 'province_rural_income', 'province_urban_income',
                         'province_income_ratio', 'province_avg_income', 'province_urban_dibao', 'province_rural_dibao']

for var in province_numeric_vars:
    if var in panel_with_province.columns:
        missing_count = panel_with_province[var].isna().sum()
        if missing_count > 0:
            median_val = panel_with_province[var].median()
            panel_with_province[var] = panel_with_province[var].fillna(median_val)
            print(f"  {var}: filled {missing_count} with median ({median_val:.2f})")

# ============================================================
# 6. 创建省级衍生变量
# ============================================================
print("\n[Step 6] Creating derived provincial variables...")

# 相对收入（家庭收入/省级平均收入）
panel_with_province['relative_income_to_province'] = (
    panel_with_province['y22_income_per'] / panel_with_province['province_rural_income']
)

# 低保缺口（省级低保标准*12 - 家庭人均收入）
panel_with_province['dibao_gap'] = (
    panel_with_province['province_rural_dibao'] * 12 - panel_with_province['y22_income_per']
)

# 经济发展水平分组
panel_with_province['gdp_level'] = pd.qcut(
    panel_with_province['province_gdp'],
    q=3,
    labels=['低', '中', '高']
)

print(f"  Created: relative_income_to_province, dibao_gap, gdp_level")

# ============================================================
# 7. 保存最终数据集
# ============================================================
print("\n[Step 7] Saving final dataset...")

output_file = OUTPUT_PATH + "panel_dataset_final.csv"
panel_with_province.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  Saved: {output_file}")

# 同时更新原文件
panel_with_province.to_csv(OUTPUT_PATH + "panel_dataset_2018_2022.csv", index=False, encoding='utf-8-sig')
print(f"  Updated: panel_dataset_2018_2022.csv")

# ============================================================
# 8. 输出摘要
# ============================================================
print("\n" + "=" * 70)
print("Provincial Data Merge Complete!")
print("=" * 70)

print(f"\nFinal Dataset Summary:")
print(f"  Sample size: {len(panel_with_province):,} households")
print(f"  Variables: {panel_with_province.shape[1]}")

print(f"\nNew Provincial Variables:")
new_vars = ['province_gdp', 'province_rural_income', 'province_income_ratio',
            'province_rural_dibao', 'relative_income_to_province']
for var in new_vars:
    if var in panel_with_province.columns:
        print(f"  {var}: mean={panel_with_province[var].mean():.2f}")

print(f"\nVariables List:")
print(panel_with_province.columns.tolist())

print("\n" + "=" * 70)
