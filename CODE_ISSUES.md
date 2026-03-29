# 代码问题清单与修复建议

> 生成时间：2026-03-25
> 状态：已分析，部分已修复

---

## 一、已确认的代码问题

### 1.1 失业率变量（unemployment_rate）

**问题描述**：
- 文件：`10_extract_shock_variables.py`
- 问题：农村失业率98.1%为0，区分度极低
- 原因：CFPS数据中务农不算失业，农村失业率确实接近0

**当前状态**：
- ✅ 不是代码bug，是数据特性
- ✅ 保留`has_unemployment`二元变量（1.9%家庭有失业人员）
- ✅ 在模型中SHAP值为0，但保留以覆盖特殊情况

**建议**：
```python
# 在特征选择时添加警告
if df['unemployment_rate'].nunique() <= 1 or df['unemployment_rate'].std() < 0.1:
    print("警告：失业率变量区分度低，建议使用has_unemployment替代")
```

---

### 1.2 省级变量多重共线性

**问题描述**：
- 文件：`11_merge_province_data.py`、`12_model_training_optimized.py`
- 问题：`province_rural_dibao`和`province_rural_income`高度相关（VIF>13）
- 影响：可能导致系数估计不稳定

**当前状态**：
- ✅ 已在`14_comprehensive_optimization.py`中完成VIF检验
- ⚠️ 未在建模代码中处理

**建议修复**（在`12_model_training_optimized.py`中添加）：
```python
# 方案1：删除高共线性变量
high_vif_cols = ['province_rural_dibao']  # 保留province_rural_income
feature_cols = [c for c in feature_cols if c not in high_vif_cols]

# 方案2：使用PCA降维
from sklearn.decomposition import PCA
province_cols = ['province_rural_dibao', 'province_rural_income', 'province_income_ratio']
pca = PCA(n_components=2)
X_province_pca = pca.fit_transform(X[province_cols])
```

---

### 1.3 健康冲击变量定义

**问题描述**：
- 文件：`10_extract_shock_variables.py`
- 问题：`has_health_shock`与返贫负相关(-0.03)，与预期相反
- 原因：定义过于宽松（有慢性病OR自评健康差即算冲击）

**当前状态**：
- ✅ 已在`14_comprehensive_optimization.py`中分析
- ✅ 中介效应分析解释了这一现象（健康通过收入影响贫困）

**建议**：论文中说明健康冲击定义的局限性

---

## 二、已废弃/归档的代码

### 2.1 早期单期数据代码

| 文件 | 状态 | 说明 |
|------|------|------|
| `01_data_exploration.py` | 🗑️ 归档 | 早期2022单期数据探索 |
| `02_variable_search.py` | 🗑️ 归档 | 早期变量搜索 |
| `03_health_variables.py` | 🗑️ 归档 | 早期健康变量提取 |
| `04_build_dataset.py` | 🗑️ 归档 | 早期数据集构建 |
| `05_descriptive_stats.py` | 🗑️ 归档 | 早期描述性统计 |
| `06_model_training.py` | 🗑️ 归档 | 早期模型训练（SMOTE版本） |
| `07_shap_analysis.py` | 🗑️ 归档 | 早期SHAP分析 |
| `08_threshold_optimization.py` | 🗑️ 归档 | 早期阈值优化 |

### 2.2 当前使用的代码

| 文件 | 状态 | 说明 |
|------|------|------|
| `09_build_panel_data.py` | ✅ 主代码 | 构建面板数据 |
| `10_extract_shock_variables.py` | ✅ 主代码 | 提取外部冲击变量 |
| `11_merge_province_data.py` | ✅ 主代码 | 合并省级数据 |
| `12_model_training_optimized.py` | ✅ 主代码 | 模型训练（无数据泄露） |
| `13_shap_analysis_final.py` | ✅ 主代码 | SHAP分析 |
| `14_comprehensive_optimization.py` | ✅ 主代码 | 综合优化（VIF、CV、稳健性） |
| `15_supplementary_analysis.py` | ✅ 主代码 | 补充分析（成本-收益、OR值） |

---

## 三、代码运行顺序

### 3.1 完整流程（数据已构建）

```bash
# 数据已构建完成，可直接运行分析
python code/14_comprehensive_optimization.py  # 综合优化分析
python code/15_supplementary_analysis.py      # 补充分析
```

### 3.2 完整流程（从头开始）

```bash
# 1. 构建面板数据
python code/09_build_panel_data.py

# 2. 提取外部冲击变量
python code/10_extract_shock_variables.py

# 3. 合并省级数据
python code/11_merge_province_data.py

# 4. 模型训练
python code/12_model_training_optimized.py

# 5. SHAP分析
python code/13_shap_analysis_final.py

# 6. 综合优化
python code/14_comprehensive_optimization.py

# 7. 补充分析
python code/15_supplementary_analysis.py
```

---

## 四、代码质量检查

### 4.1 数据泄露检查 ✅

**文件**：`12_model_training_optimized.py`

```python
# 排除的泄露变量
leakage_cols = [
    'fid18', 'poverty_2022', 'poverty_dynamic',
    'y18_income_per', 'y20_income_per', 'y22_income_per',
    'income_log',  # 直接与收入相关
    'relative_income_to_province',  # 直接与收入相关
    'dibao_gap',  # 直接与收入相关
]
```

### 4.2 样本不平衡处理 ✅

**文件**：`14_comprehensive_optimization.py`

- 已对比5种方法：No Balancing, Class Weight, SMOTE, ADASYN, SMOTE-Tomek
- 结论：No Balancing效果最好（AUC=0.944, F1=0.775）

### 4.3 交叉验证 ✅

**文件**：`14_comprehensive_optimization.py`

- 5折分层交叉验证
- LightGBM: AUC=0.937(±0.016), F1=0.740(±0.021)

---

## 五、建议的代码改进

### 5.1 添加警告信息

在`12_model_training_optimized.py`中添加：

```python
# 检查失业率变量
if 'unemployment_rate' in X.columns:
    zero_rate = (X['unemployment_rate'] == 0).mean()
    if zero_rate > 0.9:
        print(f"警告：失业率变量{zero_rate:.1%}为0，区分度低")

# 检查省级变量共线性
from statsmodels.stats.outliers_influence import variance_inflation_factor
province_cols = ['province_rural_dibao', 'province_rural_income']
for col in province_cols:
    if col in X.columns:
        vif = variance_inflation_factor(X.values, X.columns.get_loc(col))
        if vif > 10:
            print(f"警告：{col} VIF={vif:.2f}，存在高共线性")
```

### 5.2 统一随机种子

确保所有脚本使用相同的随机种子：

```python
RANDOM_STATE = 42  # 在config.py中定义
```

---

## 六、代码归档建议

### 6.1 应删除/移动到archive的文件

```
code/
├── archive/           ← 创建归档文件夹
│   ├── 01-08_*.py    ← 早期单期数据代码
│   └── 15_fix_unemployment_variable.py  ← 已废弃
├── 09_build_panel_data.py
├── 10_extract_shock_variables.py
├── 11_merge_province_data.py
├── 12_model_training_optimized.py
├── 13_shap_analysis_final.py
├── 14_comprehensive_optimization.py
└── 15_supplementary_analysis.py
```

---

*检查完成时间：2026-03-25*
