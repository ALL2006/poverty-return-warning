"""
CFPS 2022 SHAP深度分析
=============================
目标：四维度SHAP可解释性分析
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import joblib
import warnings
import os
warnings.filterwarnings('ignore')

# 设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

DATA_PATH = "E:/工作区/全国大学生统计建模大赛/data/processed/"
OUTPUT_PATH = "E:/工作区/全国大学生统计建模大赛/output/"
os.makedirs(OUTPUT_PATH, exist_ok=True)

print("=" * 70)
print("SHAP Deep Analysis")
print("=" * 70)

# ============================================================
# 1. 加载数据和模型
# ============================================================
print("\n[Step 1] Loading data and model...")

X_test = pd.read_csv(OUTPUT_PATH + "X_test.csv")
y_test = pd.read_csv(OUTPUT_PATH + "y_test.csv")['y_true']
predictions = pd.read_csv(OUTPUT_PATH + "best_model_predictions.csv")

model = joblib.load(OUTPUT_PATH + "best_model.pkl")

print(f"  X_test: {X_test.shape}")
print(f"  Model: {type(model).__name__}")

# 变量标签
var_labels = {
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

X_test_labeled = X_test.rename(columns=var_labels)

# ============================================================
# 2. 计算SHAP值
# ============================================================
print("\n[Step 2] Computing SHAP values...")

explainer = shap.TreeExplainer(model)
shap_values_raw = explainer.shap_values(X_test)

print(f"  Raw SHAP shape: {np.array(shap_values_raw).shape}")

# 对于Random Forest二分类，取正类（索引1）的SHAP值
if isinstance(shap_values_raw, list):
    shap_values = shap_values_raw[1]
elif len(np.array(shap_values_raw).shape) == 3:
    shap_values = shap_values_raw[:, :, 1]
else:
    shap_values = shap_values_raw

print(f"  SHAP values shape: {shap_values.shape}")

# ============================================================
# 3. 全局特征重要性
# ============================================================
print("\n[Step 3] Global feature importance...")

# 柱状图
fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_labeled, plot_type="bar", show=False, max_display=13)
plt.title('SHAP Global Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig8_shap_importance_bar.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig8_shap_importance_bar.png")

# 蜂群图
fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_labeled, show=False, max_display=13)
plt.title('SHAP Feature Impact Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig9_shap_beeswarm.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig9_shap_beeswarm.png")

# 特征重要性表
mean_shap = np.abs(shap_values).mean(axis=0)
importance_df = pd.DataFrame({
    'Feature': X_test.columns,
    'Label': [var_labels.get(f, f) for f in X_test.columns],
    'Mean_SHAP': mean_shap
}).sort_values('Mean_SHAP', ascending=False)

importance_df.to_csv(OUTPUT_PATH + "shap_feature_importance.csv", index=False, encoding='utf-8-sig')

print("\n  Top 5 features:")
for idx, row in importance_df.head(5).iterrows():
    print(f"    {row['Label']}: {row['Mean_SHAP']:.4f}")

# ============================================================
# 4. 局部风险归因（瀑布图）
# ============================================================
print("\n[Step 4] Local risk attribution...")

y_prob = predictions['y_prob'].values

# 选择典型样本
high_risk_idx = np.argmax(y_prob)
low_risk_idx = np.argmin(y_prob)
mid_risk_idx = np.argmin(np.abs(y_prob - 0.5))

samples = {'High_Risk': high_risk_idx, 'Medium_Risk': mid_risk_idx, 'Low_Risk': low_risk_idx}

# 获取base_value
if isinstance(explainer.expected_value, list):
    base_value = explainer.expected_value[1]
else:
    base_value = explainer.expected_value[1] if len(explainer.expected_value) > 1 else explainer.expected_value

print(f"  Base value: {base_value}")

for name, idx in samples.items():
    fig, ax = plt.subplots(figsize=(10, 8))

    explanation = shap.Explanation(
        values=shap_values[idx],
        base_values=base_value,
        data=X_test_labeled.iloc[idx].values,
        feature_names=X_test_labeled.columns.tolist()
    )

    shap.waterfall_plot(explanation, show=False, max_display=10)
    plt.title(f'SHAP Waterfall - {name.replace("_", " ")}\n(Predicted: {y_prob[idx]:.1%})',
              fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH + f'fig10_{name}_waterfall.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: fig10_{name}_waterfall.png")

# ============================================================
# 5. 风险分层分析
# ============================================================
print("\n[Step 5] Stratified SHAP analysis...")

risk_tiers = pd.cut(y_prob, bins=[0, 0.3, 0.6, 1.0], labels=['Low', 'Medium', 'High'])

fig, axes = plt.subplots(1, 3, figsize=(18, 8))

for i, tier in enumerate(['Low', 'Medium', 'High']):
    ax = axes[i]
    mask = risk_tiers == tier
    count = mask.sum()

    if count > 0:
        tier_shap = shap_values[mask]
        tier_importance = np.abs(tier_shap).mean(axis=0)
        sorted_idx = np.argsort(tier_importance)

        ax.barh(range(len(sorted_idx)), tier_importance[sorted_idx], color='steelblue')
        ax.set_yticks(range(len(sorted_idx)))
        ax.set_yticklabels([var_labels.get(X_test.columns[j], X_test.columns[j]) for j in sorted_idx], fontsize=8)
        ax.set_xlabel('Mean |SHAP|')
        ax.set_title(f'{tier} Risk (n={count})', fontweight='bold')

plt.suptitle('SHAP Feature Importance by Risk Tier', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig11_shap_stratified.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig11_shap_stratified.png")

# ============================================================
# 6. 依赖图
# ============================================================
print("\n[Step 6] SHAP dependence plots...")

top_features = importance_df.head(3)['Feature'].tolist()

for i, feature in enumerate(top_features):
    fig, ax = plt.subplots(figsize=(10, 6))
    feature_idx = X_test.columns.get_loc(feature)

    shap.dependence_plot(feature_idx, shap_values, X_test, ax=ax, show=False)
    ax.set_xlabel(var_labels.get(feature, feature), fontsize=11)
    ax.set_ylabel('SHAP Value', fontsize=11)
    ax.set_title(f'Dependence: {var_labels.get(feature, feature)}', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH + f'fig12_dependence_{i+1}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: fig12_dependence_{i+1}.png ({feature})")

# ============================================================
# 7. 保存SHAP值
# ============================================================
print("\n[Step 7] Saving SHAP values...")

shap_df = pd.DataFrame(shap_values, columns=[var_labels.get(c, c) for c in X_test.columns])
shap_df['y_true'] = y_test.values
shap_df['y_prob'] = y_prob
shap_df['risk_tier'] = risk_tiers.astype(str)
shap_df.to_csv(OUTPUT_PATH + "shap_values.csv", index=False, encoding='utf-8-sig')
print("  Saved: shap_values.csv")

print("\n" + "=" * 70)
print("SHAP Analysis Complete!")
print("=" * 70)

print("\nKey Findings:")
for idx, row in importance_df.head(5).iterrows():
    print(f"  {idx+1}. {row['Label']}: {row['Mean_SHAP']:.4f}")

print(f"\nRisk Distribution:")
for tier in ['Low', 'Medium', 'High']:
    count = (risk_tiers == tier).sum()
    print(f"  {tier}: {count} ({count/len(risk_tiers)*100:.1f}%)")
