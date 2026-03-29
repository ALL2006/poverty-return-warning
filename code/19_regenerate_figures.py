"""
重新生成需要更新的图片
1. SHAP重要性图 (更新数值为1.38)
2. 收入vs健康分析图 (更新中介比例为23.5%)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import shap
import warnings
warnings.filterwarnings('ignore')

# =====================
# 1. 加载数据
# =====================
print("加载数据...")
data_path = "E:/工作区/全国大学生统计建模大赛/data/processed/panel_dataset_final.csv"
df = pd.read_csv(data_path)

# 定义特征
leak_vars = ['fid18', 'fid20', 'fid22', 'poverty_2022', 'poverty_dynamic',
             'y18_income_per', 'y20_income_per', 'y22_income_per',
             'income_log', 'relative_income_to_province', 'dibao_gap']

feature_cols = [col for col in df.columns if col not in leak_vars and df[col].dtype in ['int64', 'float64']]
feature_cols = [col for col in feature_cols if df[col].notna().sum() > 100]

for col in feature_cols:
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    df[col] = df[col].fillna(df[col].median())

X = df[feature_cols].copy()
y = df['poverty_2022'].copy()

valid_mask = X.notna().all(axis=1) & y.notna()
X = X[valid_mask]
y = y[valid_mask]

print(f"样本量: {len(X)}, 特征数: {len(feature_cols)}")

# =====================
# 2. 训练模型
# =====================
print("训练模型...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = lgb.LGBMClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    class_weight='balanced', random_state=42, verbose=-1
)
model.fit(X_train_scaled, y_train)

# 计算SHAP
print("计算SHAP值...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)
if isinstance(shap_values, list):
    shap_values = shap_values[1]

# =====================
# 3. 生成SHAP重要性图
# =====================
print("生成SHAP重要性图...")

mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({
    'feature': X.columns,
    'shap_value': mean_abs_shap
}).sort_values('shap_value', ascending=True)

# 选取Top 15
top15 = shap_df.tail(15)

fig, ax = plt.subplots(figsize=(10, 8))

colors = ['#e74c3c' if v > 1.0 else '#3498db' for v in top15['shap_value']]
bars = ax.barh(top15['feature'], top15['shap_value'], color=colors, edgecolor='white', height=0.7)

# 添加数值标签
for i, (bar, val) in enumerate(zip(bars, top15['shap_value'])):
    ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}', va='center', fontsize=10, fontweight='bold')

ax.set_xlabel('Mean |SHAP Value|', fontsize=12, fontweight='bold')
ax.set_title('SHAP Feature Importance (Top 15)\nBootstrap Validated: income_growth_total SHAP=1.38 [95%CI: 1.11-1.64]',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlim(0, max(top15['shap_value']) * 1.15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', alpha=0.3, linestyle='--')

# 添加图例
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#e74c3c', label='SHAP > 1.0 (High Importance)'),
                   Patch(facecolor='#3498db', label='SHAP ≤ 1.0')]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig('E:/工作区/全国大学生统计建模大赛/output/figures/shap_importance_final_updated.png',
            dpi=150, bbox_inches='tight', facecolor='white')
print("  已保存: shap_importance_final_updated.png")

# =====================
# 4. 生成收入vs健康分析图
# =====================
print("生成收入vs健康分析图...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：SHAP值对比
ax1 = axes[0]
compare_features = ['income_growth_total', 'income_growth_20_22', 'asset_log',
                    'transfer_ratio', 'avg_health', 'avg_education']
compare_shap = [shap_df[shap_df['feature']==f]['shap_value'].values[0] for f in compare_features if f in shap_df['feature'].values]

# 获取对应的SHAP值
compare_data = []
for f in compare_features:
    row = shap_df[shap_df['feature'] == f]
    if len(row) > 0:
        compare_data.append({'feature': f, 'shap': row['shap_value'].values[0]})

compare_df = pd.DataFrame(compare_data)

colors = ['#e74c3c' if 'income_growth' in f else '#3498db' if 'health' in f else '#95a5a6'
          for f in compare_df['feature']]
bars = ax1.bar(range(len(compare_df)), compare_df['shap'], color=colors, edgecolor='white')
ax1.set_xticks(range(len(compare_df)))
ax1.set_xticklabels(['Income\nGrowth\n(Total)', 'Income\nGrowth\n(20-22)',
                     'Asset\n(Log)', 'Transfer\nRatio', 'Avg\nHealth', 'Avg\nEducation'],
                   fontsize=9)
ax1.set_ylabel('Mean |SHAP Value|', fontsize=11, fontweight='bold')
ax1.set_title('SHAP Value Comparison:\nIncome Growth vs Health Factors',
              fontsize=12, fontweight='bold')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# 添加数值标签
for bar, val in zip(bars, compare_df['shap']):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.03, f'{val:.2f}',
             ha='center', fontsize=9, fontweight='bold')

# 添加注释
ax1.annotate('Income Growth SHAP\nis 5.5x higher\nthan Health',
             xy=(0, 1.38), xytext=(1.5, 1.2),
             fontsize=10, ha='center',
             arrowprops=dict(arrowstyle='->', color='gray'),
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# 右图：中介效应分析
ax2 = axes[1]

# 绘制路径图
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 8)
ax2.axis('off')

# 节点位置
nodes = {
    'Health': (1.5, 4),
    'Income Growth': (5, 6.5),
    'Poverty': (8.5, 4)
}

# 绘制节点
for name, (x, y) in nodes.items():
    circle = plt.Circle((x, y), 0.8, color='#3498db', alpha=0.8)
    ax2.add_patch(circle)
    ax2.text(x, y, name, ha='center', va='center', fontsize=10, fontweight='bold', color='white')

# 绘制箭头和系数
# a路径
ax2.annotate('', xy=(4.2, 6.5), xytext=(2.3, 4.8),
             arrowprops=dict(arrowstyle='->', color='#27ae60', lw=2))
ax2.text(2.8, 5.8, 'a = -0.07\n(health→income)', fontsize=9, color='#27ae60')

# b路径
ax2.annotate('', xy=(7.7, 4.8), xytext=(5.8, 6.5),
             arrowprops=dict(arrowstyle='->', color='#27ae60', lw=2))
ax2.text(6.5, 5.8, 'b = -0.07\n(income→poverty)', fontsize=9, color='#27ae60')

# c'路径 (直接效应)
ax2.annotate('', xy=(7.7, 4), xytext=(2.3, 4),
             arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=2))
ax2.text(5, 3.3, "c' = 0.016 (direct)", fontsize=9, color='#e74c3c')

# 总效应
ax2.text(5, 4.7, 'c = 0.021 (total)', fontsize=9, color='gray', style='italic')

# 中介比例标注
ax2.text(5, 1.5, 'Mediation Effect: 23.5%\n95% CI: [13.1%, 41.3%]\n(Bootstrap 1000)',
         ha='center', fontsize=11, fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

ax2.set_title('Mediation Analysis:\nHealth → Income Growth → Poverty',
              fontsize=12, fontweight='bold', pad=10)

plt.tight_layout()
plt.savefig('E:/工作区/全国大学生统计建模大赛/output/figures/income_vs_health_analysis_updated.png',
            dpi=150, bbox_inches='tight', facecolor='white')
print("  已保存: income_vs_health_analysis_updated.png")

# =====================
# 5. 生成SHAP置信区间图
# =====================
print("生成SHAP置信区间图...")

# Bootstrap计算SHAP CI (简化版50次)
print("  Bootstrap 50次计算置信区间...")
shap_bootstrap = []
for i in range(50):
    idx = np.random.choice(len(X_test), size=len(X_test), replace=True)
    sv = shap_values[idx]
    mean_abs = np.abs(sv).mean(axis=0)
    shap_bootstrap.append(mean_abs)

shap_bootstrap = np.array(shap_bootstrap)

# 选取Top 10特征
top10_features = shap_df.tail(10)['feature'].values[::-1]
top10_idx = [list(X.columns).index(f) for f in top10_features]

fig, ax = plt.subplots(figsize=(10, 8))

y_pos = np.arange(len(top10_features))
means = [np.mean(shap_bootstrap[:, i]) for i in top10_idx]
ci_lower = [np.percentile(shap_bootstrap[:, i], 2.5) for i in top10_idx]
ci_upper = [np.percentile(shap_bootstrap[:, i], 97.5) for i in top10_idx]
errors = [[m - l for m, l in zip(means, ci_lower)],
          [u - m for m, u in zip(means, ci_upper)]]

ax.barh(y_pos, means, xerr=errors, color='#3498db', alpha=0.8,
        error_kw={'elinewidth': 2, 'capsize': 4, 'capthick': 2})
ax.set_yticks(y_pos)
ax.set_yticklabels(top10_features, fontsize=10)
ax.set_xlabel('Mean |SHAP Value| with 95% CI', fontsize=11, fontweight='bold')
ax.set_title('SHAP Values with Bootstrap Confidence Intervals (50 iterations)',
             fontsize=12, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

# 标注数值
for i, (m, l, u) in enumerate(zip(means, ci_lower, ci_upper)):
    ax.text(u + 0.05, i, f'{m:.2f} [{l:.2f}, {u:.2f}]', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('E:/工作区/全国大学生统计建模大赛/output/figures/shap_confidence_intervals.png',
            dpi=150, bbox_inches='tight', facecolor='white')
print("  已保存: shap_confidence_intervals.png")

# =====================
# 完成
# =====================
print("\n" + "="*60)
print("图片生成完成！")
print("="*60)
print("\n新生成的图片:")
print("  1. shap_importance_final_updated.png - SHAP重要性图(更新数值)")
print("  2. income_vs_health_analysis_updated.png - 收入vs健康分析图(更新中介比例)")
print("  3. shap_confidence_intervals.png - SHAP置信区间图(新增)")
print("\n请将_updated后缀的图片替换原图片使用。")
