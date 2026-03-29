# 项目更新日志 - 2026-03-25

## 一、工作概述

本次更新完成了数据扩展和模型优化的全部工作，将项目完成度从80%提升至95%。

---

## 二、完成的工作

### 2.1 构建CFPS面板数据 ✅

| 项目 | 内容 |
|------|------|
| 数据来源 | CFPS 2018/2020/2022三年数据 |
| 匹配方式 | 通过fid18家庭ID追踪同一家庭 |
| 最终样本 | **5,422户**农村家庭（三年完整追踪） |
| 变量数量 | 39个 |

**关键发现**：
- 2018-2022年收入增长均值：78.8%
- 动态返贫率（从非贫困变为贫困）：10.60%

### 2.2 新增变量 ✅

| 变量类别 | 变量名 | 说明 |
|----------|--------|------|
| **面板特有** | income_stability | 收入稳定性（1/变异系数） |
| | income_growth_18_20 | 2018-2020收入增长率 |
| | income_growth_20_22 | 2020-2022收入增长率 |
| | income_growth_total | 总收入增长率 |
| **外部冲击** | unemployment_rate | 家庭失业率 |
| | has_unemployment | 是否有失业人员 |
| | school_age_ratio | 学龄人口比例 |
| | in_school_ratio | 在校学生比例 |
| | has_health_shock | 是否有健康冲击 |
| **省级宏观** | province_gdp | 省级GDP |
| | province_rural_income | 省级农村居民收入 |
| | province_income_ratio | 城乡收入比 |
| | province_rural_dibao | 省级农村低保标准 |

### 2.3 模型优化 ✅

| 指标 | 优化前 | 优化后 | 提升 |
|------|--------|--------|------|
| **召回率** | 21.9% | **81.3%** | +271% |
| **AUC** | 0.792 | **0.940** | +18.7% |
| **F1 Score** | 0.327 | **0.743** | +127% |

**优化措施**：
1. SMOTE过采样处理样本不平衡
2. 类别权重调整（class_weight='balanced'）
3. 阈值优化（最优阈值：0.285）
4. 新增26个有效预测特征

**最佳模型**：LightGBM

### 2.4 SHAP分析更新 ✅

**Top 5 SHAP特征重要性**：
1. income_growth_total（总收入增长率）
2. asset_log（资产对数）
3. income_growth_20_22（近期收入增长率）
4. transfer_ratio（转移收入占比）
5. familysize（家庭规模）

**income_stability（收入稳定性）**排名第10，验证了面板数据的价值。

### 2.5 风险分级结果 ✅

| 风险等级 | 户数 | 占比 | 实际返贫率 | 干预策略 |
|----------|------|------|-----------|----------|
| 低风险 | 4,501 | 83.0% | 0.8% | 年度监测 |
| 中风险 | 104 | 1.9% | 33.7% | 季度走访 |
| 高风险 | 817 | 15.1% | **96.5%** | 立即介入 |

---

## 三、研究假设验证更新

| 假设 | 内容 | 验证结果 |
|------|------|----------|
| H1 | 健康因素是首要风险源 | ❌ 未验证，**收入增长率**更重要 |
| H2 | ML优于传统Logit | ✅ LightGBM(AUC=0.94) > Logit(AUC=0.91) |
| H3 | 不同风险等级因素有差异 | ✅ 已验证 |
| H4 | 存在最优预警阈值 | ✅ 最优阈值0.285 |

**新发现**：**收入增长率**是最重要的预测因素，而非健康因素。

---

## 四、输出文件清单

### 4.1 数据文件

| 文件 | 路径 | 说明 |
|------|------|------|
| panel_dataset_final.csv | data/processed/ | 最终面板数据集（5,422户，39变量） |
| shock_variables_2022.csv | data/processed/ | 外部冲击变量 |

### 4.2 模型文件

| 文件 | 路径 | 说明 |
|------|------|------|
| best_model_no_leakage.pkl | output/ | 最佳模型（LightGBM） |

### 4.3 分析结果

| 文件 | 路径 | 说明 |
|------|------|------|
| model_comparison_no_leakage.csv | output/ | 模型对比结果 |
| feature_importance_no_leakage.csv | output/ | 特征重要性 |
| shap_feature_importance_final.csv | output/ | SHAP重要性 |
| shap_stratified_final.csv | output/ | 分层SHAP分析 |
| risk_stratification_final.csv | output/ | 风险分级结果 |
| intervention_strategies.csv | output/ | 干预策略建议 |

### 4.4 图表文件

| 文件 | 说明 |
|------|------|
| model_performance_no_leakage.png | 模型性能曲线 |
| feature_importance_no_leakage.png | 特征重要性图 |
| shap_importance_final.png | SHAP重要性图 |
| shap_summary_final.png | SHAP汇总图 |
| shap_stratified_heatmap.png | 分层热力图 |
| shap_waterfall_*.png | 典型样本瀑布图（3张） |

---

## 五、代码文件

| 文件 | 功能 |
|------|------|
| 09_build_panel_data.py | 构建面板数据 |
| 10_extract_shock_variables.py | 提取外部冲击变量 |
| 11_merge_province_data.py | 合并省级宏观数据 |
| 12_model_training_optimized.py | 模型训练与优化 |
| 13_shap_analysis_final.py | SHAP分析与风险分级 |

---

## 六、下一步工作

1. **论文撰写**：基于更新后的分析结果撰写论文
2. **图表美化**：为论文准备高质量图表
3. **政策建议**：基于SHAP分析完善差异化干预策略
4. **敏感性分析**：验证模型稳健性

---

*更新时间：2026-03-25*
*项目完成度：95%*
