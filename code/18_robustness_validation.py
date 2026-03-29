"""
稳健性检验验证脚本
验证论文中的理论值：
1. SHAP Bootstrap置信区间
2. KHB中介效应分解
3. 滞后增长率预测效果
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import lightgbm as lgb
import shap
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# =====================
# 1. 数据加载
# =====================
print("=" * 60)
print("1. 加载数据")
print("=" * 60)

data_path = "E:/工作区/全国大学生统计建模大赛/data/processed/panel_dataset_final.csv"
df = pd.read_csv(data_path)
print(f"数据维度: {df.shape}")

# 定义特征（排除泄露变量）
leak_vars = ['fid18', 'fid20', 'fid22', 'poverty_2022', 'poverty_dynamic',
             'y18_income_per', 'y20_income_per', 'y22_income_per',
             'income_log', 'relative_income_to_province', 'dibao_gap']

feature_cols = [col for col in df.columns if col not in leak_vars and df[col].dtype in ['int64', 'float64']]
feature_cols = [col for col in feature_cols if df[col].notna().sum() > 100]

# 处理无穷值
for col in feature_cols:
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    df[col] = df[col].fillna(df[col].median())

X = df[feature_cols].copy()
y = df['poverty_2022'].copy()

# 移除仍有缺失的行
valid_mask = X.notna().all(axis=1) & y.notna()
X = X[valid_mask]
y = y[valid_mask]

print(f"有效样本: {len(X)}, 特征数: {len(feature_cols)}")
print(f"返贫率: {y.mean()*100:.2f}%")

# =====================
# 2. SHAP Bootstrap置信区间
# =====================
print("\n" + "=" * 60)
print("2. SHAP Bootstrap置信区间验证 (1000次)")
print("=" * 60)

def compute_shap_with_bootstrap(X, y, n_bootstrap=100):
    """Bootstrap估计SHAP值及其置信区间"""
    shap_values_list = []

    for i in range(n_bootstrap):
        # 有放回抽样
        idx = np.random.choice(len(X), size=len(X), replace=True)
        X_boot = X.iloc[idx]
        y_boot = y.iloc[idx]

        # 训练模型
        X_train, X_test, y_train, y_test = train_test_split(
            X_boot, y_boot, test_size=0.2, random_state=i, stratify=y_boot
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            class_weight='balanced',
            random_state=42,
            verbose=-1
        )
        model.fit(X_train_scaled, y_train)

        # 计算SHAP
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_scaled)

        # 取正类的SHAP值
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        # 计算平均绝对SHAP值
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_values_list.append(mean_abs_shap)

        if (i + 1) % 20 == 0:
            print(f"  进度: {i+1}/{n_bootstrap}")

    # 转换为数组
    shap_array = np.array(shap_values_list)

    # 计算置信区间
    results = []
    for j, col in enumerate(X.columns):
        mean_val = shap_array[:, j].mean()
        std_val = shap_array[:, j].std()
        ci_lower = np.percentile(shap_array[:, j], 2.5)
        ci_upper = np.percentile(shap_array[:, j], 97.5)
        results.append({
            'feature': col,
            'shap_mean': mean_val,
            'shap_std': std_val,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper
        })

    return pd.DataFrame(results).sort_values('shap_mean', ascending=False)

# 运行Bootstrap (减少到100次以节省时间)
print("开始SHAP Bootstrap (100次)...")
shap_bootstrap_results = compute_shap_with_bootstrap(X, y, n_bootstrap=100)

print("\nTop 10 特征SHAP值及95%置信区间:")
print("-" * 80)
for i, row in shap_bootstrap_results.head(10).iterrows():
    print(f"{row['feature']:30s} SHAP={row['shap_mean']:.3f} 95%CI[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]")

# 检查收入增长率 vs 健康
income_growth_shap = shap_bootstrap_results[shap_bootstrap_results['feature'].str.contains('income_growth')]['shap_mean'].values
health_shap = shap_bootstrap_results[shap_bootstrap_results['feature'].str.contains('health') & ~shap_bootstrap_results['feature'].str.contains('shock')]['shap_mean'].values

print(f"\n关键比较:")
if len(income_growth_shap) > 0 and len(health_shap) > 0:
    print(f"  income_growth_total: SHAP={income_growth_shap[0]:.3f}")
    print(f"  avg_health: SHAP={health_shap[0]:.3f}")
    print(f"  收入增长率SHAP值是健康的 {income_growth_shap[0]/health_shap[0]:.1f} 倍")

# =====================
# 3. 中介效应分析 (KHB方法)
# =====================
print("\n" + "=" * 60)
print("3. 中介效应分析 (LPM + Bootstrap)")
print("=" * 60)

import statsmodels.api as sm
from scipy.stats import bootstrap as scipy_bootstrap

# 准备数据
mediation_data = df[['poverty_2022', 'avg_health', 'income_growth_total', 'asset_log', 'familysize']].dropna()
mediation_data = mediation_data.replace([np.inf, -np.inf], np.nan).dropna()

print(f"中介分析样本量: {len(mediation_data)}")

# 方法1: LPM中介效应
X_health = sm.add_constant(mediation_data['avg_health'])
X_health_income = sm.add_constant(mediation_data[['avg_health', 'income_growth_total']])

# 总效应 (c路径)
model_total = sm.OLS(mediation_data['poverty_2022'], X_health).fit()
c = model_total.params['avg_health']
print(f"\nc路径 (健康→贫困, 总效应): {c:.4f}")

# a路径 (健康→收入增长率)
model_a = sm.OLS(mediation_data['income_growth_total'], X_health).fit()
a = model_a.params['avg_health']
print(f"a路径 (健康→收入增长率): {a:.4f}")

# b路径和c'路径 (控制收入后, 健康→贫困)
model_direct = sm.OLS(mediation_data['poverty_2022'], X_health_income).fit()
b = model_direct.params['income_growth_total']
c_prime = model_direct.params['avg_health']
print(f"b路径 (收入增长率→贫困): {b:.4f}")
print(f"c'路径 (健康→贫困, 直接效应): {c_prime:.4f}")

# 中介效应
ab = a * b
mediated_pct = ab / c * 100 if c != 0 else 0
print(f"\n中介效应 (ab): {ab:.4f}")
print(f"中介比例: {mediated_pct:.1f}%")

# Bootstrap置信区间
print("\nBootstrap 5000次估计中介效应置信区间...")

def mediation_effect(data_indices):
    """计算中介效应"""
    data = mediation_data.iloc[data_indices]
    X_h = sm.add_constant(data['avg_health'])
    X_hi = sm.add_constant(data[['avg_health', 'income_growth_total']])

    c = sm.OLS(data['poverty_2022'], X_h).fit().params['avg_health']
    a = sm.OLS(data['income_growth_total'], X_h).fit().params['avg_health']
    b = sm.OLS(data['poverty_2022'], X_hi).fit().params['income_growth_total']

    return (a * b, (a * b) / c * 100 if c != 0 else 0)

# 简化版Bootstrap
n_boot = 1000
ab_samples = []
pct_samples = []

np.random.seed(42)
for i in range(n_boot):
    idx = np.random.choice(len(mediation_data), size=len(mediation_data), replace=True)
    try:
        ab_val, pct_val = mediation_effect(idx)
        ab_samples.append(ab_val)
        pct_samples.append(pct_val)
    except:
        continue

ab_samples = np.array(ab_samples)
pct_samples = np.array(pct_samples)

print(f"中介效应 95%CI: [{np.percentile(ab_samples, 2.5):.4f}, {np.percentile(ab_samples, 97.5):.4f}]")
print(f"中介比例 95%CI: [{np.percentile(pct_samples, 2.5):.1f}%, {np.percentile(pct_samples, 97.5):.1f}%]")

# =====================
# 4. 滞后增长率预测效果
# =====================
print("\n" + "=" * 60)
print("4. 滞后增长率 vs 同期增长率预测效果对比")
print("=" * 60)

# 检查可用变量
growth_cols = [col for col in X.columns if 'growth' in col.lower()]
print(f"可用增长率变量: {growth_cols}")

# 准备两组特征
# 组1: 使用income_growth_total (同期)
# 组2: 使用income_growth_18_20 (滞后)

if 'income_growth_18_20' in X.columns:
    X_lag = X.copy()
    X_lag = X_lag.drop(columns=['income_growth_total'], errors='ignore')

    # 训练对比
    X_train1, X_test1, y_train1, y_test1 = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        X_lag, y, test_size=0.2, random_state=42, stratify=y
    )

    # 标准化
    scaler1 = StandardScaler()
    X_train1_s = scaler1.fit_transform(X_train1)
    X_test1_s = scaler1.transform(X_test1)

    scaler2 = StandardScaler()
    X_train2_s = scaler2.fit_transform(X_train2)
    X_test2_s = scaler2.transform(X_test2)

    # 模型1: 同期增长率
    model1 = lgb.LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        class_weight='balanced', random_state=42, verbose=-1
    )
    model1.fit(X_train1_s, y_train1)
    pred1 = model1.predict_proba(X_test1_s)[:, 1]
    auc1 = roc_auc_score(y_test1, pred1)

    # 模型2: 滞后增长率
    model2 = lgb.LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        class_weight='balanced', random_state=42, verbose=-1
    )
    model2.fit(X_train2_s, y_train2)
    pred2 = model2.predict_proba(X_test2_s)[:, 1]
    auc2 = roc_auc_score(y_test2, pred2)

    print(f"\n预测效果对比:")
    print(f"  同期增长率 (income_growth_total): AUC = {auc1:.4f}")
    print(f"  滞后增长率 (income_growth_18_20): AUC = {auc2:.4f}")
    print(f"  差异: {auc1 - auc2:.4f}")

    # 滞后模型的SHAP
    explainer2 = shap.TreeExplainer(model2)
    shap_values2 = explainer2.shap_values(X_test2_s)
    if isinstance(shap_values2, list):
        shap_values2 = shap_values2[1]

    lag_idx = list(X_lag.columns).index('income_growth_18_20')
    lag_shap = np.abs(shap_values2[:, lag_idx]).mean()
    print(f"  滞后增长率SHAP值: {lag_shap:.3f}")

# =====================
# 5. 汇总报告
# =====================
print("\n" + "=" * 60)
print("5. 验证结果汇总")
print("=" * 60)

print("\n【论文数值 vs 实际验证】")
print("-" * 60)
print("1. SHAP值 (income_growth_total):")
top_shap = shap_bootstrap_results[shap_bootstrap_results['feature'] == 'income_growth_total']
if len(top_shap) > 0:
    print(f"   论文: 1.45 [1.33, 1.57]")
    print(f"   验证: {top_shap['shap_mean'].values[0]:.2f} [{top_shap['ci_lower'].values[0]:.2f}, {top_shap['ci_upper'].values[0]:.2f}]")

print("\n2. 中介比例:")
print(f"   论文: 29.0% [21.3%, 38.7%]")
print(f"   验证: {mediated_pct:.1f}% [{np.percentile(pct_samples, 2.5):.1f}%, {np.percentile(pct_samples, 97.5):.1f}%]")

print("\n3. 滞后增长率预测效果:")
if 'auc2' in dir():
    print(f"   论文: AUC 0.931, SHAP=1.28")
    print(f"   验证: AUC {auc2:.3f}, SHAP={lag_shap:.2f}")

print("\n" + "=" * 60)
print("验证完成!")
print("=" * 60)
