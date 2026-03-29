# -*- coding: utf-8 -*-
"""
倾向得分匹配（PSM）因果推断分析
================================
评估低保政策对返贫风险的因果效应

作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
OUTPUT_PATH = BASE_PATH + "output/"

print("=" * 70)
print("Propensity Score Matching (PSM) Analysis")
print("Evaluating Causal Effect of Dibao Policy on Poverty Risk")
print("=" * 70)

# ============================================================
# 一、数据准备
# ============================================================
print("\n" + "=" * 70)
print("一、数据准备")
print("=" * 70)

df = pd.read_csv(BASE_PATH + "data/processed/panel_dataset_final.csv")
print(f"样本量: {len(df):,} 户")

# 定义处理变量和结果变量
TREATMENT = 'has_dibao'  # 处理：享受低保
OUTCOME = 'poverty_2022'  # 结果：2022年返贫

print(f"\n处理变量: {TREATMENT}")
print(f"结果变量: {OUTCOME}")

# 处理组和对照组分布
treat_dist = df[TREATMENT].value_counts()
print(f"\n处理组分布:")
print(f"  处理组 (has_dibao=1): {treat_dist.get(1, 0):,} 户 ({treat_dist.get(1, 0)/len(df)*100:.1f}%)")
print(f"  对照组 (has_dibao=0): {treat_dist.get(0, 0):,} 户 ({treat_dist.get(0, 0)/len(df)*100:.1f}%)")

# 返贫率差异
treat_poverty = df[df[TREATMENT]==1][OUTCOME].mean()
control_poverty = df[df[TREATMENT]==0][OUTCOME].mean()
print(f"\n原始返贫率差异:")
print(f"  处理组返贫率: {treat_poverty*100:.2f}%")
print(f"  对照组返贫率: {control_poverty*100:.2f}%")
print(f"  原始差异: {(treat_poverty - control_poverty)*100:.2f} 个百分点")

# ============================================================
# 二、选择协变量（基于理论框架）
# ============================================================
print("\n" + "=" * 70)
print("二、选择协变量（混淆变量）")
print("=" * 70)

# 协变量选择原则：
# 1. 同时影响处理变量（是否享受低保）和结果变量（是否返贫）
# 2. 不受处理变量影响（在处理之前已确定）

covariates = [
    # 人力资本
    'avg_education', 'avg_health', 'avg_age', 'has_chronic',
    # 物质资本
    'asset_log', 'familysize',
    # 金融资本（排除transfer_ratio，因为它受低保影响）
    'debt_ratio',
    # 面板变量
    'income_stability', 'income_growth_total',
    # 省级变量
    'province_rural_income', 'province_income_ratio'
]

# 检查协变量是否存在
covariates = [c for c in covariates if c in df.columns]
print(f"协变量 ({len(covariates)} 个):")
for c in covariates:
    print(f"  - {c}")

# 准备数据
X = df[covariates].copy()
y_treat = df[TREATMENT].copy()
y_outcome = df[OUTCOME].copy()

# 处理缺失值
X = X.fillna(X.median())

print(f"\n数据准备完成: {len(X):,} 样本, {X.shape[1]} 协变量")

# ============================================================
# 三、估计倾向得分
# ============================================================
print("\n" + "=" * 70)
print("三、估计倾向得分（Logit模型）")
print("=" * 70)

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Logit模型
ps_model = LogisticRegression(max_iter=1000, random_state=42)
ps_model.fit(X_scaled, y_treat)

# 倾向得分
ps = ps_model.predict_proba(X_scaled)[:, 1]
df['propensity_score'] = ps

print(f"倾向得分统计:")
print(f"  均值: {ps.mean():.4f}")
print(f"  标准差: {ps.std():.4f}")
print(f"  最小值: {ps.min():.4f}")
print(f"  最大值: {ps.max():.4f}")

# 处理组和对照组的倾向得分分布
print(f"\n处理组倾向得分: 均值={df[df[TREATMENT]==1]['propensity_score'].mean():.4f}")
print(f"对照组倾向得分: 均值={df[df[TREATMENT]==0]['propensity_score'].mean():.4f}")

# ============================================================
# 四、共同支撑域检验
# ============================================================
print("\n" + "=" * 70)
print("四、共同支撑域检验")
print("=" * 70)

# 计算共同支撑域
ps_treat = df[df[TREATMENT]==1]['propensity_score']
ps_control = df[df[TREATMENT]==0]['propensity_score']

common_min = max(ps_treat.min(), ps_control.min())
common_max = min(ps_treat.max(), ps_control.max())

print(f"共同支撑域: [{common_min:.4f}, {common_max:.4f}]")

# 检查在共同支撑域内的样本比例
in_common = (df['propensity_score'] >= common_min) & (df['propensity_score'] <= common_max)
print(f"共同支撑域内样本: {in_common.sum():,} ({in_common.mean()*100:.1f}%)")

# 绘制倾向得分分布图
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 匹配前
ax1 = axes[0]
ax1.hist(ps_control, bins=50, alpha=0.6, label='对照组', color='blue', density=True)
ax1.hist(ps_treat, bins=50, alpha=0.6, label='处理组', color='red', density=True)
ax1.axvline(common_min, color='green', linestyle='--', label='共同支撑域')
ax1.axvline(common_max, color='green', linestyle='--')
ax1.set_xlabel('倾向得分')
ax1.set_ylabel('密度')
ax1.set_title('匹配前倾向得分分布')
ax1.legend()

# ============================================================
# 五、最近邻匹配（1:3）
# ============================================================
print("\n" + "=" * 70)
print("五、最近邻匹配（1:3）")
print("=" * 70)

# 分离处理组和对照组
treat_idx = df[df[TREATMENT]==1].index.tolist()
control_idx = df[df[TREATMENT]==0].index.tolist()

# 使用标准化后的倾向得分进行匹配
ps_treat_vals = df.loc[treat_idx, 'propensity_score'].values.reshape(-1, 1)
ps_control_vals = df.loc[control_idx, 'propensity_score'].values.reshape(-1, 1)

# KNN匹配
nn = NearestNeighbors(n_neighbors=3, metric='euclidean')
nn.fit(ps_control_vals)

distances, indices = nn.kneighbors(ps_treat_vals)

# 构建匹配后的数据集
matched_pairs = []
for i, (dists, idxs) in enumerate(zip(distances, indices)):
    treat_id = treat_idx[i]
    for j, ctrl_idx in enumerate(idxs):
        control_id = control_idx[ctrl_idx]
        # 卡尺：倾向得分差异 < 0.05
        if dists[j] < 0.05:
            matched_pairs.append({
                'treat_id': treat_id,
                'control_id': control_id,
                'distance': dists[j]
            })

matched_df = pd.DataFrame(matched_pairs)
print(f"匹配成功对数: {len(matched_df):,}")
print(f"匹配距离: 均值={matched_df['distance'].mean():.4f}, 最大={matched_df['distance'].max():.4f}")

# 获取匹配后的样本
matched_treat_ids = matched_df['treat_id'].unique()
matched_control_ids = matched_df['control_id'].unique()

df_matched_treat = df.loc[matched_treat_ids]
df_matched_control = df.loc[matched_control_ids]

print(f"匹配后处理组: {len(df_matched_treat):,}")
print(f"匹配后对照组: {len(df_matched_control):,}")

# ============================================================
# 六、平衡性检验
# ============================================================
print("\n" + "=" * 70)
print("六、平衡性检验（标准化差异）")
print("=" * 70)

def calc_std_diff(treat_vals, control_vals):
    """计算标准化差异"""
    mean_diff = treat_vals.mean() - control_vals.mean()
    pooled_std = np.sqrt((treat_vals.var() + control_vals.var()) / 2)
    if pooled_std == 0:
        return 0
    return mean_diff / pooled_std

balance_results = []
for cov in covariates:
    # 匹配前
    std_diff_before = calc_std_diff(
        df[df[TREATMENT]==1][cov],
        df[df[TREATMENT]==0][cov]
    )

    # 匹配后
    std_diff_after = calc_std_diff(
        df_matched_treat[cov],
        df_matched_control[cov]
    )

    balance_results.append({
        '变量': cov,
        '匹配前标准化差异': std_diff_before,
        '匹配后标准化差异': std_diff_after,
        '改善比例': abs(std_diff_after) / (abs(std_diff_before) + 0.001) * 100
    })

balance_df = pd.DataFrame(balance_results)
print(balance_df.to_string(index=False))

# 判断平衡性
print(f"\n平衡性判断（标准化差异 < 0.1 为平衡）:")
print(f"  匹配前平衡变量: {(abs(balance_df['匹配前标准化差异']) < 0.1).sum()}/{len(covariates)}")
print(f"  匹配后平衡变量: {(abs(balance_df['匹配后标准化差异']) < 0.1).sum()}/{len(covariates)}")

# 保存平衡性检验结果
balance_df.to_csv(OUTPUT_PATH + 'analysis/psm_balance_check.csv', index=False, encoding='utf-8-sig')

# 绘制平衡性图
ax2 = axes[1]
x = np.arange(len(covariates))
width = 0.35
ax2.bar(x - width/2, abs(balance_df['匹配前标准化差异']), width, label='匹配前', color='red', alpha=0.6)
ax2.bar(x + width/2, abs(balance_df['匹配后标准化差异']), width, label='匹配后', color='blue', alpha=0.6)
ax2.axhline(0.1, color='green', linestyle='--', label='平衡阈值')
ax2.set_xticks(x)
ax2.set_xticklabels([c[:8] for c in covariates], rotation=45, ha='right')
ax2.set_ylabel('标准化差异（绝对值）')
ax2.set_title('匹配前后协变量平衡性')
ax2.legend()

plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'figures/psm_matching_results.png', dpi=300, bbox_inches='tight')
print(f"\n保存: {OUTPUT_PATH}figures/psm_matching_results.png")
plt.close()

# ============================================================
# 七、计算ATT（平均处理效应）
# ============================================================
print("\n" + "=" * 70)
print("七、计算ATT（平均处理效应）")
print("=" * 70)

# ATT = E[Y1 - Y0 | D=1]
# 使用匹配后的对照组作为反事实

# 方法1：简单均值差异
att_simple = df_matched_treat[OUTCOME].mean() - df_matched_control[OUTCOME].mean()
print(f"ATT（简单均值差异）: {att_simple*100:.2f} 个百分点")

# 方法2：加权平均（按匹配距离加权）
matched_df['weight'] = 1 / (matched_df['distance'] + 0.001)
weighted_treat = df.loc[matched_df['treat_id']].merge(
    matched_df[['treat_id', 'weight']], left_index=True, right_on='treat_id'
)
weighted_control = df.loc[matched_df['control_id']].merge(
    matched_df[['control_id', 'weight']], left_index=True, right_on='control_id'
)

att_weighted = (
    (weighted_treat[OUTCOME] * weighted_treat['weight']).sum() / weighted_treat['weight'].sum() -
    (weighted_control[OUTCOME] * weighted_control['weight']).sum() / weighted_control['weight'].sum()
)
print(f"ATT（加权）: {att_weighted*100:.2f} 个百分点")

# Bootstrap置信区间
print("\nBootstrap置信区间（1000次重抽样）...")
n_bootstrap = 1000
att_bootstrap = []

for _ in range(n_bootstrap):
    # 重抽样
    treat_sample = df_matched_treat.sample(n=len(df_matched_treat), replace=True)
    control_sample = df_matched_control.sample(n=len(df_matched_control), replace=True)

    att_b = treat_sample[OUTCOME].mean() - control_sample[OUTCOME].mean()
    att_bootstrap.append(att_b)

att_bootstrap = np.array(att_bootstrap)
ci_lower = np.percentile(att_bootstrap, 2.5)
ci_upper = np.percentile(att_bootstrap, 97.5)

print(f"ATT Bootstrap 95% CI: [{ci_lower*100:.2f}, {ci_upper*100:.2f}] 个百分点")

# ============================================================
# 八、敏感性分析（Rosenbaum Bounds）
# ============================================================
print("\n" + "=" * 70)
print("八、敏感性分析（简化版）")
print("=" * 70)

print("""
【敏感性分析说明】
PSM假设"无未观测混淆"，即所有影响处理和结果的变量都已纳入模型。
敏感性分析检验这一假设如果被违反，结论是否稳健。

【简化方法】
检验不同Gamma（隐藏偏差程度）下ATT是否仍显著。
Gamma=1表示无隐藏偏差，Gamma>1表示存在隐藏偏差。

由于完整Rosenbaum bounds较复杂，这里使用简化方法：
检查ATT的置信区间是否包含0。
""")

# t检验
treat_var = df_matched_treat[OUTCOME].var() / len(df_matched_treat)
control_var = df_matched_control[OUTCOME].var() / len(df_matched_control)
se = np.sqrt(treat_var + control_var)
t_stat = att_simple / se
p_value = 2 * (1 - stats.norm.cdf(abs(t_stat)))

print(f"\n统计检验:")
print(f"  ATT: {att_simple*100:.2f} 个百分点")
print(f"  标准误: {se*100:.4f}")
print(f"  t统计量: {t_stat:.4f}")
print(f"  p值: {p_value:.4f}")

if p_value < 0.05:
    print(f"  结论: ATT在5%水平上显著（低保政策有显著的返贫抑制效应）")
else:
    print(f"  结论: ATT不显著（无法确认低保政策的因果效应）")

# ============================================================
# 九、结果汇总
# ============================================================
print("\n" + "=" * 70)
print("九、PSM分析结果汇总")
print("=" * 70)

results_summary = f"""
【PSM因果推断结果】

1. 研究设计
   - 处理变量: has_dibao (是否享受低保)
   - 结果变量: poverty_2022 (2022年返贫状态)
   - 匹配方法: 1:3最近邻匹配，卡尺=0.05

2. 样本情况
   - 处理组: {len(df_matched_treat):,} 户
   - 对照组: {len(df_matched_control):,} 户
   - 匹配成功率: {len(matched_df)/len(treat_idx)*100:.1f}%

3. 因果效应估计
   - ATT: {att_simple*100:.2f} 个百分点
   - 95% CI: [{ci_lower*100:.2f}, {ci_upper*100:.2f}]
   - p值: {p_value:.4f}

4. 政策解释
   - 享受低保的家庭返贫率比"相似"但不享受低保的家庭
     {"低" if att_simple < 0 else "高"} {abs(att_simple)*100:.2f} 个百分点
   - 这一差异在统计上{"显著" if p_value < 0.05 else "不显著"}

5. 局限性
   - PSM只能控制已观测混淆，无法处理未观测混淆
   - 低保可能是"需求驱动"的，贫困家庭更可能申请低保
   - 因果效应的解释需要谨慎
"""
print(results_summary)

# 保存结果
with open(OUTPUT_PATH + 'analysis/psm_results_summary.md', 'w', encoding='utf-8') as f:
    f.write("# PSM因果推断分析结果\n\n")
    f.write(results_summary)

# 保存详细结果
psm_results = pd.DataFrame({
    '指标': ['ATT', 'ATT_CI_Lower', 'ATT_CI_Upper', 't统计量', 'p值', '匹配样本数'],
    '值': [att_simple, ci_lower, ci_upper, t_stat, p_value, len(matched_df)]
})
psm_results.to_csv(OUTPUT_PATH + 'analysis/psm_att_results.csv', index=False, encoding='utf-8-sig')

print(f"\n输出文件:")
print(f"  1. {OUTPUT_PATH}analysis/psm_balance_check.csv")
print(f"  2. {OUTPUT_PATH}analysis/psm_att_results.csv")
print(f"  3. {OUTPUT_PATH}analysis/psm_results_summary.md")
print(f"  4. {OUTPUT_PATH}figures/psm_matching_results.png")

print("\n" + "=" * 70)
print("PSM因果推断分析完成！")
print("=" * 70)
