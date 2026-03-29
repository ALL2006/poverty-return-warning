"""
CFPS 2022 描述性统计分析
=============================
生成论文所需的描述性统计表和图表
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 路径设置
DATA_PATH = "E:/工作区/全国大学生统计建模大赛/data/processed/"
OUTPUT_PATH = "E:/工作区/全国大学生统计建模大赛/output/"

os.makedirs(OUTPUT_PATH, exist_ok=True)

print("=" * 70)
print("CFPS 2022 Descriptive Statistics Analysis")
print("=" * 70)

# ============================================================
# 1. 读取数据
# ============================================================
print("\n[Step 1] Loading analysis dataset...")

df = pd.read_csv(DATA_PATH + "analysis_dataset_2022.csv")
print(f"  Data loaded: {len(df):,} households, {df.shape[1]} variables")

# ============================================================
# 2. 变量标签
# ============================================================
var_labels = {
    'poverty': '返贫状态',
    'income_log': '人均收入对数',
    'debt_ratio': '负债率',
    'asset_log': '资产对数',
    'transfer_ratio': '转移收入占比',
    'avg_education': '平均教育年限',
    'avg_health': '自评健康',
    'has_chronic': '有慢性病患者',
    'medical_ratio': '医疗支出占比',
    'insurance_rate': '医保覆盖率',
    'pension_rate': '养老保险覆盖率',
    'has_dibao': '享受低保',
    'familysize22': '家庭规模',
    'is_minority': '少数民族',
    'avg_age': '平均年龄'
}

# ============================================================
# 3. 描述性统计表
# ============================================================
print("\n[Step 2] Creating descriptive statistics table...")

# 连续变量统计
continuous_vars = ['income_log', 'debt_ratio', 'asset_log', 'transfer_ratio',
                   'avg_education', 'avg_health', 'medical_ratio', 'avg_age']

stats_list = []
for var in continuous_vars:
    if var in df.columns:
        stats_list.append({
            'Variable': var_labels.get(var, var),
            'N': df[var].notna().sum(),
            'Mean': df[var].mean(),
            'Std': df[var].std(),
            'Min': df[var].min(),
            'P25': df[var].quantile(0.25),
            'Median': df[var].quantile(0.50),
            'P75': df[var].quantile(0.75),
            'Max': df[var].max()
        })

# 二元变量统计
binary_vars = ['poverty', 'has_chronic', 'has_dibao', 'is_minority']

for var in binary_vars:
    if var in df.columns:
        stats_list.append({
            'Variable': var_labels.get(var, var),
            'N': df[var].notna().sum(),
            'Mean': df[var].mean(),
            'Std': df[var].std(),
            'Min': df[var].min(),
            'P25': '-',
            'Median': '-',
            'P75': '-',
            'Max': df[var].max(),
            'Rate (%)': df[var].mean() * 100
        })

df_stats = pd.DataFrame(stats_list)
print(df_stats.to_string(index=False))

# 保存统计表
df_stats.to_csv(OUTPUT_PATH + "descriptive_statistics.csv", index=False, encoding='utf-8-sig')
print(f"\n  Saved: {OUTPUT_PATH}descriptive_statistics.csv")

# ============================================================
# 4. 分组统计（返贫 vs 非返贫）
# ============================================================
print("\n[Step 3] Creating group comparison (poverty vs non-poverty)...")

group_stats = []
for var in continuous_vars:
    if var in df.columns:
        poor = df[df['poverty'] == 1][var].dropna()
        non_poor = df[df['poverty'] == 0][var].dropna()

        group_stats.append({
            'Variable': var_labels.get(var, var),
            'Non-poverty Mean': non_poor.mean(),
            'Non-poverty Std': non_poor.std(),
            'Poverty Mean': poor.mean(),
            'Poverty Std': poor.std(),
            'Difference': poor.mean() - non_poor.mean(),
            'T-stat': (poor.mean() - non_poor.mean()) / np.sqrt(non_poor.std()**2/len(non_poor) + poor.std()**2/len(poor))
        })

df_group = pd.DataFrame(group_stats)
print(df_group.to_string(index=False))

df_group.to_csv(OUTPUT_PATH + "group_comparison.csv", index=False, encoding='utf-8-sig')
print(f"\n  Saved: {OUTPUT_PATH}group_comparison.csv")

# ============================================================
# 5. 可视化
# ============================================================
print("\n[Step 4] Creating visualizations...")

# 5.1 返贫率饼图
fig, ax = plt.subplots(figsize=(8, 6))
poverty_counts = df['poverty'].value_counts()
colors = ['#66c2a5', '#fc8d62']
labels = ['未返贫', '返贫']
ax.pie(poverty_counts.values, labels=labels, autopct='%1.1f%%',
       colors=colors, explode=(0, 0.05), shadow=True, startangle=90)
ax.set_title('农村家庭返贫率分布 (n=4,681)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig1_poverty_rate.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig1_poverty_rate.png")

# 5.2 核心变量分布对比（返贫 vs 非返贫）
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

plot_vars = [
    ('income_log', '人均收入对数'),
    ('asset_log', '资产对数'),
    ('avg_education', '平均教育年限'),
    ('avg_health', '自评健康'),
    ('debt_ratio', '负债率'),
    ('medical_ratio', '医疗支出占比')
]

for idx, (var, label) in enumerate(plot_vars):
    ax = axes[idx // 3, idx % 3]
    if var in df.columns:
        df[df['poverty'] == 0][var].hist(ax=ax, bins=30, alpha=0.6, label='未返贫', color='#66c2a5')
        df[df['poverty'] == 1][var].hist(ax=ax, bins=30, alpha=0.6, label='返贫', color='#fc8d62')
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel('频数', fontsize=10)
        ax.legend()

plt.suptitle('返贫与非返贫家庭核心变量分布对比', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig2_variable_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig2_variable_distribution.png")

# 5.3 相关性热力图
fig, ax = plt.subplots(figsize=(12, 10))

# 选择主要变量
corr_vars = ['poverty', 'income_log', 'debt_ratio', 'asset_log', 'transfer_ratio',
             'avg_education', 'avg_health', 'has_chronic', 'medical_ratio',
             'has_dibao', 'avg_age']
corr_vars = [v for v in corr_vars if v in df.columns]

corr_matrix = df[corr_vars].corr()

# 重命名行列标签
rename_map = {v: var_labels.get(v, v) for v in corr_vars}
corr_matrix = corr_matrix.rename(index=rename_map, columns=rename_map)

sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, ax=ax, annot_kws={'size': 8})
ax.set_title('变量相关性矩阵', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig3_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig3_correlation_matrix.png")

# 5.4 省份返贫率分布
if 'province' in df.columns:
    fig, ax = plt.subplots(figsize=(14, 6))

    province_poverty = df.groupby('province')['poverty'].agg(['mean', 'count'])
    province_poverty = province_poverty[province_poverty['count'] >= 20]  # 至少20个样本
    province_poverty = province_poverty.sort_values('mean', ascending=False)

    colors = plt.cm.RdYlGn_r(province_poverty['mean'].values)

    bars = ax.bar(range(len(province_poverty)), province_poverty['mean'].values * 100,
                  color=colors, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('省份代码', fontsize=10)
    ax.set_ylabel('返贫率 (%)', fontsize=10)
    ax.set_title('各省份农村家庭返贫率分布', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(province_poverty)))
    ax.set_xticklabels(province_poverty.index.astype(int), rotation=90, fontsize=8)

    # 添加平均值线
    avg_rate = df['poverty'].mean() * 100
    ax.axhline(y=avg_rate, color='red', linestyle='--', linewidth=2, label=f'平均返贫率: {avg_rate:.1f}%')
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH + 'fig4_province_poverty_rate.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: fig4_province_poverty_rate.png")

# 5.5 二元变量与返贫关系
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

binary_plot_vars = [
    ('has_chronic', '有慢性病患者'),
    ('has_dibao', '享受低保'),
    ('is_minority', '少数民族'),
    ('familysize22', '家庭规模')
]

for idx, (var, label) in enumerate(binary_plot_vars):
    ax = axes[idx // 2, idx % 2]
    if var in df.columns:
        if var == 'familysize22':
            # 连续变量，按组计算
            df.groupby(var)['poverty'].mean().plot(kind='bar', ax=ax, color='steelblue')
            ax.set_xlabel(label, fontsize=10)
            ax.set_ylabel('返贫率', fontsize=10)
            ax.tick_params(axis='x', rotation=0)
        else:
            # 二元变量
            cross = pd.crosstab(df[var], df['poverty'], normalize='index')
            cross.plot(kind='bar', ax=ax, color=['#66c2a5', '#fc8d62'])
            ax.set_xlabel(label, fontsize=10)
            ax.set_ylabel('比例', fontsize=10)
            ax.legend(['未返贫', '返贫'])
            ax.tick_params(axis='x', rotation=0)

plt.suptitle('关键变量与返贫状态关系', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig5_binary_variables.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig5_binary_variables.png")

# ============================================================
# 6. 输出摘要统计
# ============================================================
print("\n" + "=" * 70)
print("Summary Statistics")
print("=" * 70)

print(f"\n样本概况:")
print(f"  总样本量: {len(df):,} 户农村家庭")
print(f"  返贫户数: {df['poverty'].sum():,} 户")
print(f"  返贫率: {df['poverty'].mean()*100:.2f}%")

print(f"\n家庭经济特征:")
print(f"  人均收入对数: 均值={df['income_log'].mean():.2f}, 标准差={df['income_log'].std():.2f}")
print(f"  资产对数: 均值={df['asset_log'].mean():.2f}, 标准差={df['asset_log'].std():.2f}")
print(f"  负债率: 均值={df['debt_ratio'].mean():.2f}, 中位数={df['debt_ratio'].median():.2f}")

print(f"\n人力资本特征:")
print(f"  平均教育年限: 均值={df['avg_education'].mean():.1f}年")
print(f"  自评健康: 均值={df['avg_health'].mean():.2f}")
print(f"  有慢性病患者家庭: {df['has_chronic'].mean()*100:.1f}%")

print(f"\n社会保障特征:")
print(f"  享受低保: {df['has_dibao'].mean()*100:.1f}%")
print(f"  养老保险覆盖率: {df['pension_rate'].mean()*100:.1f}%")

print("\n" + "=" * 70)
print("Descriptive Statistics Analysis Complete!")
print("=" * 70)
