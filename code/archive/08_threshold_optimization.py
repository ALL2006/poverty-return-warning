"""
CFPS 2022 阈值优化与分级预警
=============================
目标：
1. 阈值敏感性分析
2. 成本效益分析
3. 最优阈值确定
4. 分级预警系统构建
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
import joblib
import warnings
import os
warnings.filterwarnings('ignore')

# 设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_PATH = "E:/工作区/全国大学生统计建模大赛/output/"

print("=" * 70)
print("Threshold Optimization & Risk Stratification")
print("=" * 70)

# ============================================================
# 1. 加载数据
# ============================================================
print("\n[Step 1] Loading predictions...")

predictions = pd.read_csv(OUTPUT_PATH + "best_model_predictions.csv")
y_true = predictions['y_true'].values
y_prob = predictions['y_prob'].values

print(f"  Samples: {len(y_true):,}")
print(f"  Poverty rate: {y_true.mean()*100:.2f}%")
print(f"  Mean predicted probability: {y_prob.mean()*100:.2f}%")

# ============================================================
# 2. 阈值敏感性分析
# ============================================================
print("\n[Step 2] Threshold sensitivity analysis...")

thresholds = np.arange(0.1, 0.9, 0.01)
results = []

for t in thresholds:
    y_pred = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    results.append({
        'threshold': t,
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'f1': 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0,
        'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn
    })

df_thresholds = pd.DataFrame(results)
df_thresholds.to_csv(OUTPUT_PATH + "threshold_sensitivity.csv", index=False)

# 绘制敏感性曲线
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 准确率、精确率、召回率
ax = axes[0]
ax.plot(df_thresholds['threshold'], df_thresholds['accuracy'], 'b-', label='Accuracy', linewidth=2)
ax.plot(df_thresholds['threshold'], df_thresholds['precision'], 'g-', label='Precision', linewidth=2)
ax.plot(df_thresholds['threshold'], df_thresholds['recall'], 'r-', label='Recall', linewidth=2)
ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Threshold', fontsize=11)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Classification Metrics vs Threshold', fontweight='bold')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
ax.set_xlim(0.1, 0.9)

# F1分数
ax = axes[1]
ax.plot(df_thresholds['threshold'], df_thresholds['f1'], 'purple', linewidth=2)
optimal_idx = df_thresholds['f1'].idxmax()
optimal_threshold = df_thresholds.loc[optimal_idx, 'threshold']
ax.axvline(x=optimal_threshold, color='red', linestyle='--', label=f'Optimal: {optimal_threshold:.2f}')
ax.scatter([optimal_threshold], [df_thresholds.loc[optimal_idx, 'f1']], color='red', s=100, zorder=5)
ax.set_xlabel('Threshold', fontsize=11)
ax.set_ylabel('F1-Score', fontsize=11)
ax.set_title('F1-Score vs Threshold', fontweight='bold')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
ax.set_xlim(0.1, 0.9)

# FPR和FNR
ax = axes[2]
ax.plot(df_thresholds['threshold'], df_thresholds['fpr'], 'b-', label='FPR (False Alarm)', linewidth=2)
ax.plot(df_thresholds['threshold'], df_thresholds['fnr'], 'r-', label='FNR (Miss Rate)', linewidth=2)
ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Threshold', fontsize=11)
ax.set_ylabel('Rate', fontsize=11)
ax.set_title('Error Rates vs Threshold', fontweight='bold')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
ax.set_xlim(0.1, 0.9)

plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig13_threshold_sensitivity.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig13_threshold_sensitivity.png")

# ============================================================
# 3. 成本效益分析
# ============================================================
print("\n[Step 3] Cost-benefit analysis...")

# 假设不同成本比
cost_ratios = [5, 10, 20]  # 漏警成本:误警成本

fig, ax = plt.subplots(figsize=(12, 8))

for ratio in cost_ratios:
    C_FN = ratio  # 漏警成本（漏掉一个返贫户）
    C_FP = 1      # 误警成本（误报一个非返贫户）

    # 归一化成本
    total_cost = C_FN * df_thresholds['fn'] + C_FP * df_thresholds['fp']
    normalized_cost = total_cost / len(y_true)

    ax.plot(df_thresholds['threshold'], normalized_cost, linewidth=2,
            label=f'Cost Ratio {ratio}:1')

    # 找到最优阈值
    min_idx = normalized_cost.idxmin()
    min_cost = normalized_cost[min_idx]
    min_threshold = df_thresholds.loc[min_idx, 'threshold']

    ax.scatter([min_threshold], [min_cost], s=100, zorder=5)
    ax.annotate(f'{min_threshold:.2f}', (min_threshold, min_cost),
                textcoords="offset points", xytext=(5, 5), fontsize=9)

ax.set_xlabel('Threshold', fontsize=12)
ax.set_ylabel('Normalized Total Cost', fontsize=12)
ax.set_title('Cost-Benefit Analysis: Optimal Threshold Selection', fontsize=13, fontweight='bold')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig14_cost_benefit.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig14_cost_benefit.png")

# 计算各成本比下的最优阈值
optimal_thresholds = {}
for ratio in cost_ratios:
    C_FN = ratio
    C_FP = 1
    total_cost = C_FN * df_thresholds['fn'] + C_FP * df_thresholds['fp']
    min_idx = total_cost.idxmin()
    optimal_thresholds[ratio] = df_thresholds.loc[min_idx, 'threshold']
    print(f"  Cost ratio {ratio}:1 -> Optimal threshold = {optimal_thresholds[ratio]:.2f}")

# ============================================================
# 4. 分级预警系统
# ============================================================
print("\n[Step 4] Building risk stratification system...")

# 使用三档阈值：低风险(0-0.3), 中风险(0.3-0.6), 高风险(0.6+)
def classify_risk(prob, low=0.3, high=0.6):
    if prob < low:
        return 'Low'
    elif prob < high:
        return 'Medium'
    else:
        return 'High'

y_risk = pd.Series([classify_risk(p) for p in y_prob])

# 计算各级别的统计
risk_stats = []
for tier in ['Low', 'Medium', 'High']:
    mask = y_risk == tier
    tier_true = y_true[mask]
    tier_prob = y_prob[mask]

    risk_stats.append({
        'Risk_Tier': tier,
        'Count': mask.sum(),
        'Percentage': mask.sum() / len(y_true) * 100,
        'Actual_Poverty_Rate': tier_true.mean() * 100,
        'Mean_Predicted_Prob': tier_prob.mean() * 100,
        'Intervention': {'Low': '年度监测', 'Medium': '季度走访', 'High': '立即介入'}[tier]
    })

df_risk_stats = pd.DataFrame(risk_stats)
df_risk_stats.to_csv(OUTPUT_PATH + "risk_stratification.csv", index=False, encoding='utf-8-sig')

print("\n  Risk Stratification Summary:")
for idx, row in df_risk_stats.iterrows():
    print(f"    {row['Risk_Tier']}: n={row['Count']}, "
          f"Actual Poverty={row['Actual_Poverty_Rate']:.1f}%, "
          f"Intervention={row['Intervention']}")

# 绘制风险分层图
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 风险等级分布
ax = axes[0]
colors = ['#2ecc71', '#f39c12', '#e74c3c']
tier_counts = y_risk.value_counts().reindex(['Low', 'Medium', 'High'])
bars = ax.bar(tier_counts.index, tier_counts.values, color=colors, edgecolor='black', linewidth=1.2)

for bar, count in zip(bars, tier_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'{count}\n({count/len(y_true)*100:.1f}%)',
            ha='center', va='bottom', fontsize=11)

ax.set_ylabel('Number of Households', fontsize=11)
ax.set_title('Risk Tier Distribution', fontsize=12, fontweight='bold')
ax.set_ylim(0, max(tier_counts.values) * 1.2)

# 各等级实际返贫率
ax = axes[1]
x_pos = np.arange(3)
width = 0.35

actual_poverty = [df_risk_stats[df_risk_stats['Risk_Tier']==t]['Actual_Poverty_Rate'].values[0]
                  for t in ['Low', 'Medium', 'High']]
pred_prob = [df_risk_stats[df_risk_stats['Risk_Tier']==t]['Mean_Predicted_Prob'].values[0]
             for t in ['Low', 'Medium', 'High']]

bars1 = ax.bar(x_pos - width/2, actual_poverty, width, label='Actual Poverty Rate', color='steelblue')
bars2 = ax.bar(x_pos + width/2, pred_prob, width, label='Mean Predicted Prob', color='coral')

ax.set_xlabel('Risk Tier', fontsize=11)
ax.set_ylabel('Rate (%)', fontsize=11)
ax.set_title('Actual vs Predicted Poverty by Risk Tier', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(['Low', 'Medium', 'High'])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig15_risk_stratification.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig15_risk_stratification.png")

# ============================================================
# 5. 混淆矩阵（3×3分级）
# ============================================================
print("\n[Step 5] 3x3 Confusion matrix...")

# 将实际类别也转换为三级
y_true_tier = pd.Series([classify_risk(y) for y in y_true])

# 创建3x3混淆矩阵
tier_order = ['Low', 'Medium', 'High']
cm = np.zeros((3, 3), dtype=int)

for true_tier, pred_tier in zip(y_true_tier, y_risk):
    i = tier_order.index(true_tier)
    j = tier_order.index(pred_tier)
    cm[i, j] += 1

# 绘制混淆矩阵
fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(np.arange(3))
ax.set_yticks(np.arange(3))
ax.set_xticklabels(tier_order)
ax.set_yticklabels(tier_order)

# 添加数值
for i in range(3):
    for j in range(3):
        text = ax.text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=14)

ax.set_xlabel('Predicted Risk Tier', fontsize=12)
ax.set_ylabel('Actual Risk Tier', fontsize=12)
ax.set_title('3x3 Confusion Matrix - Risk Stratification', fontsize=13, fontweight='bold')

plt.colorbar(im, ax=ax, label='Count')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig16_3x3_confusion.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig16_3x3_confusion.png")

# 计算分级准确率
tier_accuracy = np.diag(cm).sum() / cm.sum()
print(f"\n  Tier accuracy: {tier_accuracy*100:.2f}%")

# ============================================================
# 6. 保存最终结果
# ============================================================
print("\n[Step 6] Saving final results...")

# 保存完整的预测结果
final_df = pd.DataFrame({
    'y_true': y_true,
    'y_prob': y_prob,
    'y_pred_binary': (y_prob >= 0.5).astype(int),
    'y_pred_tier': y_risk,
    'y_true_tier': y_true_tier
})
final_df.to_csv(OUTPUT_PATH + "final_predictions.csv", index=False)
print("  Saved: final_predictions.csv")

print("\n" + "=" * 70)
print("Threshold Optimization & Risk Stratification Complete!")
print("=" * 70)

print(f"\nSummary:")
print(f"  Optimal threshold (F1): {optimal_threshold:.2f}")
print(f"  Optimal thresholds (cost-based): {optimal_thresholds}")
print(f"  Risk tier accuracy: {tier_accuracy*100:.2f}%")

print(f"\nIntervention Strategy:")
for idx, row in df_risk_stats.iterrows():
    print(f"  {row['Risk_Tier']} Risk ({row['Count']} households): {row['Intervention']}")
