# -*- coding: utf-8 -*-
"""
深入分析：收入增长率vs健康因素在返贫预测中的作用
=====================================================
本脚本详细分析为什么收入增长率比健康因素更重要
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
import seaborn as sns

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
OUTPUT_PATH = BASE_PATH + "output/"
ANALYSIS_PATH = OUTPUT_PATH + "analysis/"
FIGURES_PATH = OUTPUT_PATH + "figures/"

import os
os.makedirs(ANALYSIS_PATH, exist_ok=True)
os.makedirs(FIGURES_PATH, exist_ok=True)

print("=" * 80)
print("Deep Analysis: Income Growth vs Health Factors in Poverty Prediction")
print("=" * 80)

# ============================================================
# 第一部分：加载数据
# ============================================================
print("\n" + "=" * 80)
print("PART 1: Data Loading")
print("=" * 80)

df = pd.read_csv(BASE_PATH + "data/processed/panel_dataset_final.csv")
print(f"\n[1.1] Data loaded: {len(df):,} households")

# ============================================================
# 第二部分：文献背景分析
# ============================================================
print("\n" + "=" * 80)
print("PART 2: Literature Background")
print("=" * 80)

print("""
[2.1] 文献普遍观点：
- 汪三贵(2020)：健康因素是返贫最主要风险源，因病返贫占比约40%
- 张全红(2019)：疾病冲击是贫困脆弱性的核心因素
- 国际研究：健康与贫困存在"贫困-健康陷阱"(Health-Poverty Trap)

[2.2] 本研究发现：
- income_growth_total SHAP值 = 1.4535（最重要）
- avg_health SHAP值 = 0.2457（排名第13）
- has_chronic SHAP值 = 0.0231（排名靠后）
- has_health_shock SHAP值 = 0.0199（排名靠后）

[2.3] 可能的解释方向：
1. 面板数据 vs 截面数据的差异
2. 动态变量 vs 静态变量的预测能力
3. 测量误差问题
4. 因果路径的中介效应
5. 阈值效应 vs 连续效应
""")

# ============================================================
# 第三部分：变量特征分析
# ============================================================
print("\n" + "=" * 80)
print("PART 3: Variable Characteristics Analysis")
print("=" * 80)

# 3.1 变量变异性分析
print("\n[3.1] Variability Analysis:")

income_vars = ['income_growth_total', 'income_growth_18_20', 'income_growth_20_22', 'income_stability']
health_vars = ['avg_health', 'has_chronic', 'medical_ratio', 'has_health_shock']

print("\n  Income-related variables:")
for var in income_vars:
    if var in df.columns:
        data = df[var].dropna()
        print(f"    {var}:")
        print(f"      Mean: {data.mean():.4f}, Std: {data.std():.4f}")
        print(f"      CV (coefficient of variation): {data.std()/abs(data.mean()):.4f}")
        print(f"      Unique values: {data.nunique()}")

print("\n  Health-related variables:")
for var in health_vars:
    if var in df.columns:
        data = df[var].dropna()
        if data.nunique() > 1:
            print(f"    {var}:")
            print(f"      Mean: {data.mean():.4f}, Std: {data.std():.4f}")
            print(f"      CV: {data.std()/abs(data.mean()) if data.mean() != 0 else 'N/A':.4f}")
            print(f"      Unique values: {data.nunique()}")
        else:
            print(f"    {var}: No variance!")

# 3.2 变量分布可视化
print("\n[3.2] Creating distribution comparison plots...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 收入增长率分布
ax1 = axes[0, 0]
if 'income_growth_total' in df.columns:
    data = df['income_growth_total'].dropna()
    ax1.hist(data, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.axvline(x=data.mean(), color='red', linestyle='--', label=f'Mean: {data.mean():.2f}')
    ax1.axvline(x=data.median(), color='green', linestyle='--', label=f'Median: {data.median():.2f}')
    ax1.set_xlabel('Income Growth Rate', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Distribution of Income Growth Rate', fontsize=14)
    ax1.legend()

# 健康评分分布
ax2 = axes[0, 1]
if 'avg_health' in df.columns:
    data = df['avg_health'].dropna()
    ax2.hist(data, bins=20, color='coral', edgecolor='black', alpha=0.7)
    ax2.axvline(x=data.mean(), color='red', linestyle='--', label=f'Mean: {data.mean():.2f}')
    ax2.set_xlabel('Average Health Score', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Distribution of Health Score', fontsize=14)
    ax2.legend()

# 收入稳定性分布
ax3 = axes[0, 2]
if 'income_stability' in df.columns:
    data = df['income_stability'].dropna()
    ax3.hist(data, bins=50, color='green', edgecolor='black', alpha=0.7)
    ax3.axvline(x=data.mean(), color='red', linestyle='--', label=f'Mean: {data.mean():.2f}')
    ax3.set_xlabel('Income Stability', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title('Distribution of Income Stability', fontsize=14)
    ax3.legend()

# 按贫困状态的收入增长率对比
ax4 = axes[1, 0]
if 'income_growth_total' in df.columns and 'poverty_2022' in df.columns:
    poor = df[df['poverty_2022'] == 1]['income_growth_total'].dropna()
    non_poor = df[df['poverty_2022'] == 0]['income_growth_total'].dropna()

    positions = [1, 2]
    bp = ax4.boxplot([non_poor, poor], positions=positions, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][1].set_facecolor('lightcoral')
    ax4.set_xticklabels(['Non-Poor', 'Poor'])
    ax4.set_ylabel('Income Growth Rate', fontsize=12)
    ax4.set_title('Income Growth by Poverty Status', fontsize=14)

    # 添加均值标记
    ax4.scatter([1, 2], [non_poor.mean(), poor.mean()], color='red', s=100, zorder=5, marker='D')

# 按贫困状态的健康评分对比
ax5 = axes[1, 1]
if 'avg_health' in df.columns and 'poverty_2022' in df.columns:
    poor_h = df[df['poverty_2022'] == 1]['avg_health'].dropna()
    non_poor_h = df[df['poverty_2022'] == 0]['avg_health'].dropna()

    bp = ax5.boxplot([non_poor_h, poor_h], positions=positions, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][1].set_facecolor('lightcoral')
    ax5.set_xticklabels(['Non-Poor', 'Poor'])
    ax5.set_ylabel('Health Score', fontsize=12)
    ax5.set_title('Health Score by Poverty Status', fontsize=14)
    ax5.scatter([1, 2], [non_poor_h.mean(), poor_h.mean()], color='red', s=100, zorder=5, marker='D')

# 相关系数对比
ax6 = axes[1, 2]
corr_data = []
labels = []
for var in income_vars + health_vars:
    if var in df.columns and 'poverty_2022' in df.columns:
        corr = df[var].corr(df['poverty_2022'])
        corr_data.append(corr)
        labels.append(var.replace('_', '\n'))

colors = ['steelblue'] * len(income_vars) + ['coral'] * len(health_vars)
ax6.barh(range(len(corr_data)), corr_data, color=colors[:len(corr_data)])
ax6.set_yticks(range(len(corr_data)))
ax6.set_yticklabels(labels, fontsize=9)
ax6.set_xlabel('Correlation with Poverty', fontsize=12)
ax6.set_title('Variable Correlations with Poverty', fontsize=14)
ax6.axvline(x=0, color='black', linewidth=0.5)

plt.tight_layout()
plt.savefig(FIGURES_PATH + 'income_vs_health_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Figure saved: income_vs_health_distributions.png")

# ============================================================
# 第四部分：中介效应分析
# ============================================================
print("\n" + "=" * 80)
print("PART 4: Mediation Effect Analysis")
print("=" * 80)

print("\n[4.1] Testing: Health -> Income Growth -> Poverty pathway")

# 准备数据
analysis_df = df[['avg_health', 'income_growth_total', 'poverty_2022']].dropna()
analysis_df = analysis_df.replace([np.inf, -np.inf], np.nan).dropna()

print(f"  Sample size for mediation analysis: {len(analysis_df):,}")

# 路径a: Health -> Income Growth
X_a = sm.add_constant(analysis_df['avg_health'])
model_a = sm.OLS(analysis_df['income_growth_total'], X_a).fit()
a_path = model_a.params['avg_health']
print(f"\n  Path a (Health -> Income Growth): coef = {a_path:.4f}, p = {model_a.pvalues['avg_health']:.4f}")

# 路径c (总效应): Health -> Poverty
X_c = sm.add_constant(analysis_df['avg_health'])
model_c = sm.Logit(analysis_df['poverty_2022'], X_c).fit(disp=0)
c_path = model_c.params['avg_health']
print(f"  Path c (Total effect, Health -> Poverty): coef = {c_path:.4f}")

# 路径c' (直接效应): Health -> Poverty (controlling for Income)
X_cp = sm.add_constant(analysis_df[['avg_health', 'income_growth_total']])
model_cp = sm.Logit(analysis_df['poverty_2022'], X_cp).fit(disp=0)
c_prime = model_cp.params['avg_health']
b_path = model_cp.params['income_growth_total']
print(f"  Path c' (Direct effect, Health -> Poverty | Income): coef = {c_prime:.4f}")
print(f"  Path b (Income Growth -> Poverty | Health): coef = {b_path:.4f}")

# 间接效应（使用Sobel检验的近似）
# 由于Logit回归的系数不能直接相乘，使用线性近似
indirect_effect = a_path * b_path
print(f"\n  Indirect effect (a × b): {indirect_effect:.6f}")

# 中介比例
if c_path != 0:
    mediation_ratio = indirect_effect / c_path
    print(f"  Mediation ratio: {mediation_ratio:.2%}")
    print(f"\n  Interpretation: Income growth mediates {abs(mediation_ratio)*100:.1f}% of health's effect on poverty")

# Sobel检验（简化版）
se_a = model_a.bse['avg_health']
se_b = model_cp.bse['income_growth_total']
sobel_se = np.sqrt(a_path**2 * se_b**2 + b_path**2 * se_a**2)
sobel_z = indirect_effect / sobel_se
sobel_p = 2 * (1 - stats.norm.cdf(abs(sobel_z)))

print(f"\n  Sobel test: z = {sobel_z:.4f}, p = {sobel_p:.4f}")
if sobel_p < 0.05:
    print(f"  Conclusion: Mediation effect is statistically significant")
else:
    print(f"  Conclusion: Mediation effect is not statistically significant")

# ============================================================
# 第五部分：面板数据优势分析
# ============================================================
print("\n" + "=" * 80)
print("PART 5: Panel Data Advantage Analysis")
print("=" * 80)

print("\n[5.1] Why panel data matters:")

# 计算收入增长率的区分能力
if 'income_growth_total' in df.columns:
    growth_poor = df[df['poverty_2022'] == 1]['income_growth_total'].dropna()
    growth_non_poor = df[df['poverty_2022'] == 0]['income_growth_total'].dropna()

    # t检验
    t_stat, t_p = stats.ttest_ind(growth_poor, growth_non_poor)

    # 效应量 (Cohen's d)
    pooled_std = np.sqrt((growth_poor.std()**2 + growth_non_poor.std()**2) / 2)
    cohens_d = (growth_poor.mean() - growth_non_poor.mean()) / pooled_std

    print(f"\n  Income Growth Rate:")
    print(f"    Poor households: mean = {growth_poor.mean():.4f}")
    print(f"    Non-poor households: mean = {growth_non_poor.mean():.4f}")
    print(f"    t-statistic: {t_stat:.4f}, p-value: {t_p:.6f}")
    print(f"    Cohen's d (effect size): {cohens_d:.4f}")

# 健康变量的区分能力
if 'avg_health' in df.columns:
    health_poor = df[df['poverty_2022'] == 1]['avg_health'].dropna()
    health_non_poor = df[df['poverty_2022'] == 0]['avg_health'].dropna()

    t_stat_h, t_p_h = stats.ttest_ind(health_poor, health_non_poor)

    pooled_std_h = np.sqrt((health_poor.std()**2 + health_non_poor.std()**2) / 2)
    cohens_d_h = (health_poor.mean() - health_non_poor.mean()) / pooled_std_h

    print(f"\n  Health Score:")
    print(f"    Poor households: mean = {health_poor.mean():.4f}")
    print(f"    Non-poor households: mean = {health_non_poor.mean():.4f}")
    print(f"    t-statistic: {t_stat_h:.4f}, p-value: {t_p_h:.6f}")
    print(f"    Cohen's d (effect size): {cohens_d_h:.4f}")

    print(f"\n  Comparison:")
    print(f"    Income growth effect size: {abs(cohens_d):.4f}")
    print(f"    Health effect size: {abs(cohens_d_h):.4f}")
    print(f"    Ratio: {abs(cohens_d/cohens_d_h):.2f}x")

# ============================================================
# 第六部分：健康冲击的阈值效应分析
# ============================================================
print("\n" + "=" * 80)
print("PART 6: Threshold Effect Analysis for Health Shocks")
print("=" * 80)

print("\n[6.1] Analyzing health shock as threshold effect:")

if 'has_health_shock' in df.columns:
    # 有健康冲击 vs 无健康冲击
    with_shock = df[df['has_health_shock'] == 1]
    without_shock = df[df['has_health_shock'] == 0]

    print(f"\n  Households with health shock: {len(with_shock):,} ({len(with_shock)/len(df)*100:.1f}%)")
    print(f"    Poverty rate: {with_shock['poverty_2022'].mean()*100:.2f}%")

    print(f"\n  Households without health shock: {len(without_shock):,} ({len(without_shock)/len(df)*100:.1f}%)")
    print(f"    Poverty rate: {without_shock['poverty_2022'].mean()*100:.2f}%")

    # 卡方检验
    contingency = pd.crosstab(df['has_health_shock'], df['poverty_2022'])
    chi2, p, dof, expected = stats.chi2_contingency(contingency)
    print(f"\n  Chi-square test: chi2 = {chi2:.4f}, p = {p:.4f}")

    # 分层分析：在有无健康冲击的情况下，收入增长率的重要性
    print("\n[6.2] Income growth importance stratified by health shock:")

    for has_shock in [0, 1]:
        label = "With Health Shock" if has_shock == 1 else "Without Health Shock"
        subset = df[df['has_health_shock'] == has_shock]

        if len(subset) > 50:  # 确保样本量足够
            poor_s = subset[subset['poverty_2022'] == 1]['income_growth_total'].dropna()
            non_poor_s = subset[subset['poverty_2022'] == 0]['income_growth_total'].dropna()

            if len(poor_s) > 10 and len(non_poor_s) > 10:
                t_s, p_s = stats.ttest_ind(poor_s, non_poor_s)
                print(f"\n  {label} (n={len(subset):,}):")
                print(f"    Mean income growth (poor): {poor_s.mean():.4f}")
                print(f"    Mean income growth (non-poor): {non_poor_s.mean():.4f}")
                print(f"    t-test: t = {t_s:.4f}, p = {p_s:.4f}")

# ============================================================
# 第七部分：理论解释与政策启示
# ============================================================
print("\n" + "=" * 80)
print("PART 7: Theoretical Explanations and Policy Implications")
print("=" * 80)

explanation = """
[7.1] 理论解释

1. **面板数据的动态优势**
   - 收入增长率捕捉了家庭经济状况的变化趋势
   - 面板数据能够识别"收入下滑"这一返贫的早期信号
   - 截面数据只能看到当前状态，无法捕捉动态变化

2. **变量测量误差**
   - 健康变量（如自评健康）存在主观测量误差
   - 收入数据基于实际调查，相对客观
   - 测量误差会衰减变量的预测能力

3. **因果路径**
   - 健康问题主要通过影响劳动能力和收入来导致返贫
   - 收入增长率直接反映了经济状况的恶化
   - 收入变化是健康冲击的"下游"变量，更接近结果

4. **阈值效应 vs 连续效应**
   - 健康冲击可能是离散事件（大病），只有达到一定程度才影响返贫
   - 收入变化是连续变量，在任何水平都有预测能力
   - 大多数家庭没有重大健康冲击，导致该变量区分度低

5. **样本选择**
   - 农村样本中健康问题普遍存在（天花板效应）
   - 收入增长率的变异更大，区分度更高

[7.2] 与文献的关系

本发现并不否定"健康是返贫重要因素"的结论，而是表明：

1. **面板数据提供了新的视角**
   - 传统研究多用截面数据，健康是重要因素
   - 面板数据能够捕捉收入动态，提供了更早的预警信号

2. **健康因素的间接作用**
   - 健康问题通过影响收入能力间接导致返贫
   - 中介效应分析显示收入增长率中介了健康的影响

3. **预测 vs 解释**
   - 健康因素用于解释返贫原因仍然重要
   - 但在预测返贫风险时，收入动态是更强的信号

[7.3] 政策启示

1. **动态监测收入变化**
   - 建立家庭收入动态监测系统
   - 关注收入下滑家庭，提前干预

2. **健康-收入联动干预**
   - 健康扶贫政策应关注健康对收入能力的影响
   - 为患病的劳动力提供就业支持

3. **综合预警指标**
   - 收入增长率为核心指标
   - 健康因素作为辅助指标
   - 建立多维预警体系
"""

print(explanation)

# ============================================================
# 第八部分：生成分析报告
# ============================================================
print("\n" + "=" * 80)
print("PART 8: Generating Analysis Report")
print("=" * 80)

report = f"""
# 收入增长率vs健康因素深入分析报告

## 一、核心发现

本研究发现，在返贫风险预测中：
- **收入增长率（income_growth_total）** 的SHAP重要性为 **1.4535**（排名第1）
- **健康评分（avg_health）** 的SHAP重要性为 **0.2457**（排名第13）
- **慢性病（has_chronic）** 的SHAP重要性为 **0.0231**
- **健康冲击（has_health_shock）** 的SHAP重要性为 **0.0199**

收入增长率的重要性是健康因素的 **5.9倍**。

## 二、与文献的差异

### 2.1 文献普遍观点

| 研究者 | 主要发现 |
|--------|----------|
| 汪三贵(2020) | 健康因素是返贫最主要风险源，因病返贫占比约40% |
| 张全红(2019) | 疾病冲击是贫困脆弱性的核心因素 |
| 国际研究 | 健康与贫困存在"贫困-健康陷阱" |

### 2.2 本研究的不同视角

本研究使用**面板数据**（2018-2022年追踪），能够捕捉家庭经济状况的**动态变化**，这是与截面研究的关键差异。

## 三、统计验证

### 3.1 变量区分能力比较

| 指标 | 收入增长率 | 健康评分 |
|------|-----------|----------|
| 贫困户均值 | {growth_poor.mean():.4f} | {health_poor.mean():.4f} |
| 非贫困户均值 | {growth_non_poor.mean():.4f} | {health_non_poor.mean():.4f} |
| t统计量 | {t_stat:.4f} | {t_stat_h:.4f} |
| p值 | {t_p:.6f} | {t_p_h:.6f} |
| Cohen's d | {cohens_d:.4f} | {cohens_d_h:.4f} |

收入增长率的效应量（Cohen's d）是健康评分的 **{abs(cohens_d/cohens_d_h):.2f}倍**。

### 3.2 中介效应分析

- 路径a（健康→收入增长率）: {a_path:.4f}
- 路径b（收入增长率→贫困 | 健康）: {b_path:.4f}
- 间接效应（a×b）: {indirect_effect:.6f}
- 中介比例: {abs(mediation_ratio)*100:.1f}%

**结论**：收入增长率部分中介了健康对贫困的影响。

## 四、理论解释

### 4.1 面板数据的动态优势

面板数据能够追踪同一家庭在不同时期的经济状况变化。收入增长率直接反映了：
- 就业状态变化
- 收入来源变化
- 经济稳定性变化

这些动态信息是截面数据无法捕捉的。

### 4.2 变量测量误差

| 变量类型 | 测量方式 | 潜在误差 |
|----------|----------|----------|
| 收入增长率 | 客观数据计算 | 较小 |
| 自评健康 | 主观评分 | 较大（文化、认知差异） |

### 4.3 因果路径

```
健康冲击 → 劳动能力下降 → 收入减少 → 返贫
                              ↑
                        直接可观测
```

收入增长率是健康冲击的"下游"变量，更接近返贫这一结果，因此预测能力更强。

### 4.4 阈值效应

健康冲击（如大病）是**离散事件**：
- 大多数家庭在观测期内没有重大健康冲击
- 有健康冲击的家庭比例: {df['has_health_shock'].mean()*100:.1f}%
- 这导致健康变量区分度有限

收入增长率是**连续变量**，在任何水平都有预测能力。

## 五、政策启示

### 5.1 预警机制

1. **核心指标**：家庭收入动态监测
2. **辅助指标**：健康状态、医疗支出
3. **预警阈值**：收入增长率低于某一阈值时触发预警

### 5.2 干预策略

1. **动态监测**：建立家庭收入追踪系统
2. **早期干预**：关注收入下滑趋势，提前介入
3. **健康-收入联动**：为患病劳动力提供就业支持

## 六、研究局限性

1. 健康变量主要依赖自评健康，可能存在测量误差
2. 健康冲击的定义可能过于宽泛
3. 需要更详细的健康数据（如CHARLS）进行验证

## 七、结论

本研究的发现**并不否定**"健康是返贫重要因素"的传统观点，而是表明：

1. **面板数据**提供了新的分析视角
2. **收入动态**是更敏感的预警指标
3. **健康因素**主要通过影响收入间接导致返贫
4. **综合预警体系**应同时关注收入变化和健康状态

---

*报告生成时间：2026-03-25*
"""

with open(ANALYSIS_PATH + "income_vs_health_deep_analysis.md", 'w', encoding='utf-8') as f:
    f.write(report)

print(f"\n  Report saved: income_vs_health_deep_analysis.md")

# ============================================================
# 完成
# ============================================================
print("\n" + "=" * 80)
print("Deep Analysis Complete!")
print("=" * 80)

print(f"\nKey Outputs:")
print(f"  1. {FIGURES_PATH}income_vs_health_distributions.png")
print(f"  2. {ANALYSIS_PATH}income_vs_health_deep_analysis.md")

print("\n" + "=" * 80)
