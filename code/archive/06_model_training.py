"""
CFPS 2022 返贫风险预测模型
=============================
目标：构建多模型对比的返贫风险预测模型
注意：排除income_log避免数据泄露（因变量基于收入计算）
作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, roc_curve, confusion_matrix, classification_report)
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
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
print("Return to Poverty Risk Prediction Model")
print("=" * 70)

# ============================================================
# 1. 数据准备
# ============================================================
print("\n[Step 1] Loading and preparing data...")

df = pd.read_csv(DATA_PATH + "analysis_dataset_2022.csv")
print(f"  Data loaded: {len(df):,} households")
print(f"  Columns: {df.columns.tolist()}")

target = 'poverty'
# 排除目标变量、标识变量和与因变量直接相关的income_log（数据泄露）
exclude_cols = [target, 'province', 'income_log']
feature_cols = [c for c in df.columns if c not in exclude_cols]

X = df[feature_cols].copy()
y = df[target].copy()

# 处理缺失值
for col in X.columns:
    X[col] = X[col].fillna(X[col].median())

print(f"  Features ({len(feature_cols)}): {feature_cols}")
print(f"  Target: {target}")
print(f"  Poverty rate: {y.mean()*100:.2f}%")

# 划分数据
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Train: {len(X_train):,}, Test: {len(X_test):,}")

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# 2. 模型训练
# ============================================================
print("\n[Step 2] Training models...")

# 2.1 Logistic Regression
print("\n  Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_prob = lr.predict_proba(X_test_scaled)[:, 1]

# 2.2 Random Forest
print("  Random Forest...")
rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

# 2.3 XGBoost
print("  XGBoost...")
xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                               random_state=42, use_label_encoder=False,
                               eval_metric='logloss', n_jobs=-1)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]

# 2.4 LightGBM
print("  LightGBM...")
lgb_model = lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                random_state=42, verbose=-1, n_jobs=-1)
lgb_model.fit(X_train, y_train)
lgb_pred = lgb_model.predict(X_test)
lgb_prob = lgb_model.predict_proba(X_test)[:, 1]

print("  All models trained!")

# ============================================================
# 3. 模型评估
# ============================================================
print("\n[Step 3] Evaluating models...")

def evaluate(y_true, y_pred, y_prob):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'AUC-ROC': roc_auc_score(y_true, y_prob)
    }

results = []
models = {
    'Logistic Regression': (lr_pred, lr_prob, lr, X_test_scaled),
    'Random Forest': (rf_pred, rf_prob, rf, X_test),
    'XGBoost': (xgb_pred, xgb_prob, xgb_model, X_test),
    'LightGBM': (lgb_pred, lgb_prob, lgb_model, X_test)
}

for name, (pred, prob, model, _) in models.items():
    metrics = evaluate(y_test, pred, prob)
    metrics['Model'] = name
    results.append(metrics)
    print(f"\n  {name}:")
    print(f"    Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"    Precision: {metrics['Precision']:.4f}")
    print(f"    Recall:    {metrics['Recall']:.4f}")
    print(f"    F1-Score:  {metrics['F1-Score']:.4f}")
    print(f"    AUC-ROC:   {metrics['AUC-ROC']:.4f}")

df_results = pd.DataFrame(results)
df_results.to_csv(OUTPUT_PATH + "model_comparison.csv", index=False, encoding='utf-8-sig')

# ============================================================
# 4. 交叉验证
# ============================================================
print("\n[Step 4] Cross-validation (5-Fold)...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in [('Logistic', lr), ('RF', rf), ('XGBoost', xgb_model), ('LightGBM', lgb_model)]:
    try:
        if name == 'Logistic':
            scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')
        else:
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
        print(f"  {name}: AUC = {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
    except Exception as e:
        print(f"  {name}: CV failed - {e}")

# ============================================================
# 5. ROC曲线
# ============================================================
print("\n[Step 5] Plotting ROC curves...")

fig, ax = plt.subplots(figsize=(10, 8))
colors = ['steelblue', 'forestgreen', 'coral', 'mediumpurple']

for (name, (_, prob, _, _)), color in zip(models.items(), colors):
    fpr, tpr, _ = roc_curve(y_test.values, prob)
    auc = roc_auc_score(y_test.values, prob)
    ax.plot(fpr, tpr, linewidth=2, color=color, label=f'{name} (AUC={auc:.4f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig6_roc_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig6_roc_comparison.png")

# ============================================================
# 6. 特征重要性
# ============================================================
print("\n[Step 6] Feature importance...")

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

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Logistic
ax = axes[0, 0]
imp = pd.DataFrame({'feature': feature_cols, 'importance': np.abs(lr.coef_[0])})
imp = imp.sort_values('importance', ascending=True)
imp['label'] = imp['feature'].map(var_labels).fillna(imp['feature'])
ax.barh(imp['label'], imp['importance'], color='steelblue')
ax.set_title('Logistic Regression', fontsize=11, fontweight='bold')

# Random Forest
ax = axes[0, 1]
imp = pd.DataFrame({'feature': feature_cols, 'importance': rf.feature_importances_})
imp = imp.sort_values('importance', ascending=True)
imp['label'] = imp['feature'].map(var_labels).fillna(imp['feature'])
ax.barh(imp['label'], imp['importance'], color='forestgreen')
ax.set_title('Random Forest', fontsize=11, fontweight='bold')

# XGBoost
ax = axes[1, 0]
imp = pd.DataFrame({'feature': feature_cols, 'importance': xgb_model.feature_importances_})
imp = imp.sort_values('importance', ascending=True)
imp['label'] = imp['feature'].map(var_labels).fillna(imp['feature'])
ax.barh(imp['label'], imp['importance'], color='coral')
ax.set_title('XGBoost', fontsize=11, fontweight='bold')

# LightGBM
ax = axes[1, 1]
imp = pd.DataFrame({'feature': feature_cols, 'importance': lgb_model.feature_importances_})
imp = imp.sort_values('importance', ascending=True)
imp['label'] = imp['feature'].map(var_labels).fillna(imp['feature'])
ax.barh(imp['label'], imp['importance'], color='mediumpurple')
ax.set_title('LightGBM', fontsize=11, fontweight='bold')

plt.suptitle('Feature Importance Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'fig7_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: fig7_feature_importance.png")

# 保存特征重要性
imp_df = pd.DataFrame({
    'Feature': feature_cols,
    'Label': [var_labels.get(f, f) for f in feature_cols],
    'Logistic': np.abs(lr.coef_[0]),
    'RandomForest': rf.feature_importances_,
    'XGBoost': xgb_model.feature_importances_,
    'LightGBM': lgb_model.feature_importances_
})
imp_df.to_csv(OUTPUT_PATH + "feature_importance.csv", index=False, encoding='utf-8-sig')

# ============================================================
# 7. 选择最佳模型
# ============================================================
print("\n[Step 7] Selecting best model...")

best_idx = df_results['AUC-ROC'].idxmax()
best_name = df_results.loc[best_idx, 'Model']
print(f"  Best model: {best_name} (AUC={df_results['AUC-ROC'].max():.4f})")

best_model = models[best_name][2]
best_prob = models[best_name][1]

# 保存预测结果
pd.DataFrame({'y_true': y_test.values, 'y_prob': best_prob}).to_csv(
    OUTPUT_PATH + "best_model_predictions.csv", index=False)

# 保存模型
joblib.dump(best_model, OUTPUT_PATH + f"best_model.pkl")
print(f"  Model saved: best_model.pkl")

# 保存测试数据
X_test.to_csv(OUTPUT_PATH + "X_test.csv", index=False)
pd.DataFrame({'y_true': y_test.values}).to_csv(OUTPUT_PATH + "y_test.csv", index=False)

print("\n" + "=" * 70)
print("Model Training Complete!")
print("=" * 70)
print(f"\nBest Model: {best_name}")
print(f"AUC-ROC: {df_results['AUC-ROC'].max():.4f}")
print(f"F1-Score: {df_results.loc[best_idx, 'F1-Score']:.4f}")
print(f"Recall: {df_results.loc[best_idx, 'Recall']:.4f}")
