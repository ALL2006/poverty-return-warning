# -*- coding: utf-8 -*-
"""
SHAP分析与风险分级
====================
对最佳模型进行深度SHAP分析，并实现三级风险分级
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import joblib
import shap
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
OUTPUT_PATH = BASE_PATH + "output/"
FIGURES_PATH = OUTPUT_PATH + "figures/"

import os
os.makedirs(FIGURES_PATH, exist_ok=True)

print("=" * 70)
print("SHAP Analysis and Risk Stratification")
print("=" * 70)

# ============================================================
# 1. 加载模型和数据
# ============================================================
print("\n[Step 1] Loading model and data...")

# 加载模型
model_data = joblib.load(OUTPUT_PATH + "best_model_no_leakage.pkl")
model = model_data['model']
scaler = model_data['scaler']
threshold = model_data['threshold']
feature_cols = model_data['feature_cols']

print(f"  Model: LightGBM")
print(f"  Threshold: {threshold:.3f}")
print(f"  Features: {len(feature_cols)}")

# 加载数据
df = pd.read_csv(BASE_PATH + "data/processed/panel_dataset_final.csv")
X = df[feature_cols].copy()

# 处理缺失值
for col in X.columns:
    if X[col].isnull().sum() > 0:
        X[col] = X[col].fillna(X[col].median())

print(f"  Data: {len(X):,} samples")

# ============================================================
# 2. 计算SHAP值
# ============================================================
print("\n[Step 2] Computing SHAP values...")

# 标准化
X_scaled = scaler.transform(X)

# 创建SHAP解释器
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_scaled)

# 处理多类别情况
if isinstance(shap_values, list):
    shap_values = shap_values[1]  # 取正类

print(f"  SHAP values shape: {shap_values.shape}")

# ============================================================
# 3. 全局特征重要性
# ============================================================
print("\n[Step 3] Global feature importance...")

# 计算平均绝对SHAP值
mean_shap = np.abs(shap_values).mean(axis=0)
shap_importance = pd.DataFrame({
    'Feature': feature_cols,
    'SHAP_Importance': mean_shap
}).sort_values('SHAP_Importance', ascending=False)

print(f"\n  Top 15 Features by SHAP Importance:")
print(shap_importance.head(15).to_string(index=False))

# 保存
shap_importance.to_csv(OUTPUT_PATH + "shap_feature_importance_final.csv", index=False, encoding='utf-8-sig')

# 绘制SHAP重要性图
fig, ax = plt.subplots(figsize=(10, 8))
top_features = shap_importance.head(15)
ax.barh(range(len(top_features)), top_features['SHAP_Importance'].values, color='steelblue')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'].values)
ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
ax.set_title('SHAP Feature Importance', fontsize=14)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIGURES_PATH + 'shap_importance_final.png', dpi=150, bbox_inches='tight')
print(f"\n  Figure saved: shap_importance_final.png")

# ============================================================
# 4. SHAP Summary Plot
# ============================================================
print("\n[Step 4] Creating SHAP summary plot...")

fig, ax = plt.subplots(figsize=(12, 10))
shap.summary_plot(shap_values, X, feature_names=feature_cols, show=False, max_display=15)
plt.tight_layout()
plt.savefig(FIGURES_PATH + 'shap_summary_final.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Figure saved: shap_summary_final.png")

# ============================================================
# 5. 预测概率与风险分级
# ============================================================
print("\n[Step 5] Risk stratification...")

# 计算预测概率
y_proba = model.predict_proba(X_scaled)[:, 1]

# 三级风险分级阈值
# 高风险：概率 >= 0.6
# 中风险：0.3 <= 概率 < 0.6
# 低风险：概率 < 0.3

def classify_risk(prob):
    if prob >= 0.6:
        return 'High'
    elif prob >= 0.3:
        return 'Medium'
    else:
        return 'Low'

df['risk_score'] = y_proba
df['risk_level'] = df['risk_score'].apply(classify_risk)

# 统计各风险等级
print(f"\n  Risk Level Distribution:")
risk_stats = df.groupby('risk_level').agg({
    'poverty_2022': ['count', 'sum', 'mean']
}).round(3)
risk_stats.columns = ['Count', 'Actual_Poverty', 'Poverty_Rate']
risk_stats = risk_stats.reindex(['Low', 'Medium', 'High'])

print(risk_stats)

# 计算各等级占比
total = len(df)
for level in ['Low', 'Medium', 'High']:
    count = (df['risk_level'] == level).sum()
    pct = count / total * 100
    actual_poverty_rate = df[df['risk_level'] == level]['poverty_2022'].mean() * 100
    print(f"    {level}: {count:,} ({pct:.1f}%), actual poverty rate: {actual_poverty_rate:.1f}%")

# 保存风险分级结果
risk_output = df[['fid18', 'risk_score', 'risk_level', 'poverty_2022']].copy()
risk_output.to_csv(OUTPUT_PATH + "risk_stratification_final.csv", index=False, encoding='utf-8-sig')
print(f"\n  Saved: risk_stratification_final.csv")

# ============================================================
# 6. 分层SHAP分析
# ============================================================
print("\n[Step 6] Stratified SHAP analysis...")

# 对每个风险等级计算平均SHAP值
stratified_shap = []
for level in ['Low', 'Medium', 'High']:
    mask = df['risk_level'] == level
    if mask.sum() > 0:
        level_shap = np.abs(shap_values[mask]).mean(axis=0)
        for i, feat in enumerate(feature_cols):
            stratified_shap.append({
                'Risk_Level': level,
                'Feature': feat,
                'SHAP_Value': level_shap[i]
            })

stratified_df = pd.DataFrame(stratified_shap)

# 透视表
shap_pivot = stratified_df.pivot(index='Feature', columns='Risk_Level', values='SHAP_Value')
shap_pivot = shap_pivot[['Low', 'Medium', 'High']]
shap_pivot['Mean'] = shap_pivot.mean(axis=1)
shap_pivot = shap_pivot.sort_values('Mean', ascending=False)

print(f"\n  Top 10 Features by Risk Level:")
print(shap_pivot.head(10).round(4).to_string())

# 保存
shap_pivot.to_csv(OUTPUT_PATH + "shap_stratified_final.csv", encoding='utf-8-sig')

# 绘制分层热力图
fig, ax = plt.subplots(figsize=(10, 12))
top_features_strat = shap_pivot.head(15)
im = ax.imshow(top_features_strat[['Low', 'Medium', 'High']].values, cmap='YlOrRd', aspect='auto')
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(['Low Risk', 'Medium Risk', 'High Risk'])
ax.set_yticks(range(len(top_features_strat)))
ax.set_yticklabels(top_features_strat.index)
ax.set_title('SHAP Values by Risk Level', fontsize=14)
plt.colorbar(im, ax=ax, label='Mean |SHAP|')
plt.tight_layout()
plt.savefig(FIGURES_PATH + 'shap_stratified_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Figure saved: shap_stratified_heatmap.png")

# ============================================================
# 7. 局部解释（典型样本）
# ============================================================
print("\n[Step 7] Local explanations for typical samples...")

# 选择每个风险等级的典型样本
sample_indices = {}
for level in ['Low', 'Medium', 'High']:
    level_mask = df['risk_level'] == level
    if level_mask.sum() > 0:
        # 选择该等级中概率最接近中位数的样本
        level_probs = df.loc[level_mask, 'risk_score']
        median_prob = level_probs.median()
        closest_idx = (level_probs - median_prob).abs().idxmin()
        sample_indices[level] = closest_idx

# 绘制瀑布图
for level, idx in sample_indices.items():
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
            data=X.iloc[idx].values,
            feature_names=feature_cols
        ),
        max_display=10,
        show=False
    )
    plt.title(f'SHAP Waterfall - {level} Risk Sample (Prob={df.loc[idx, "risk_score"]:.3f})', fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_PATH + f'shap_waterfall_{level.lower()}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Figure saved: shap_waterfall_{level.lower()}.png")

# ============================================================
# 8. 干预策略建议
# ============================================================
print("\n[Step 8] Intervention strategy recommendations...")

# 基于风险等级和SHAP分析的建议
intervention_strategies = {
    'High': {
        'description': '立即介入',
        'actions': [
            '优先纳入监测对象',
            '提供临时救助金',
            '就业帮扶（公益岗位）',
            '医疗保障（大病保险）'
        ],
        'monitoring_freq': '月度'
    },
    'Medium': {
        'description': '重点关注',
        'actions': [
            '季度走访跟踪',
            '技能培训推荐',
            '产业帮扶对接',
            '子女教育资助'
        ],
        'monitoring_freq': '季度'
    },
    'Low': {
        'description': '常规监测',
        'actions': [
            '年度信息更新',
            '政策宣传普及',
            '发展能力提升'
        ],
        'monitoring_freq': '年度'
    }
}

print(f"\n  Intervention Strategies:")
for level, strategy in intervention_strategies.items():
    count = (df['risk_level'] == level).sum()
    print(f"\n  {level} Risk ({count:,} households):")
    print(f"    Strategy: {strategy['description']}")
    print(f"    Monitoring: {strategy['monitoring_freq']}")
    print(f"    Actions: {', '.join(strategy['actions'][:2])}")

# 保存策略建议
strategy_df = pd.DataFrame([
    {'Risk_Level': level, **strategy, 'Count': (df['risk_level'] == level).sum()}
    for level, strategy in intervention_strategies.items()
])
strategy_df.to_csv(OUTPUT_PATH + "intervention_strategies.csv", index=False, encoding='utf-8-sig')

# ============================================================
# 9. 输出摘要
# ============================================================
print("\n" + "=" * 70)
print("SHAP Analysis and Risk Stratification Complete!")
print("=" * 70)

print(f"\nKey Findings:")
print(f"  1. Top SHAP features: {', '.join(shap_importance.head(5)['Feature'].tolist())}")
print(f"  2. Risk distribution: Low={risk_stats.loc['Low', 'Count']:,}, Medium={risk_stats.loc['Medium', 'Count']:,}, High={risk_stats.loc['High', 'Count']:,}")
print(f"  3. High-risk actual poverty rate: {risk_stats.loc['High', 'Poverty_Rate']*100:.1f}%")
print(f"  4. Low-risk actual poverty rate: {risk_stats.loc['Low', 'Poverty_Rate']*100:.1f}%")

print(f"\nOutput Files:")
print(f"  - shap_feature_importance_final.csv")
print(f"  - shap_stratified_final.csv")
print(f"  - risk_stratification_final.csv")
print(f"  - intervention_strategies.csv")
print(f"  - shap_*.png (5 figures)")

print("\n" + "=" * 70)
