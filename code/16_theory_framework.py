# -*- coding: utf-8 -*-
"""
理论框架构建脚本
================
基于可持续生计框架（SLF）和能力贫困理论构建变量体系

作者：研究团队
日期：2026-03-25
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
OUTPUT_PATH = BASE_PATH + "output/"

print("=" * 70)
print("Theory Framework Construction")
print("Based on Sustainable Livelihoods Framework (SLF)")
print("=" * 70)

# ============================================================
# 一、理论框架说明
# ============================================================
print("\n" + "=" * 70)
print("一、理论框架：可持续生计框架（SLF）")
print("=" * 70)

print("""
【理论来源】
- Chambers & Conway (1992): 可持续生计框架
- DFID (1999): 可持续生计指南
- Sen (1999): 能力贫困理论

【核心概念】
生计 = 谋生所需的能力、资产（物质/社会资源）和活动的组合
返贫风险 = 生计脆弱性 + 外部冲击 - 应对能力

【五类资本】
1. 人力资本 (Human Capital)    - 知识、技能、健康、劳动能力
2. 自然资本 (Natural Capital)  - 土地、水资源、环境
3. 物质资本 (Physical Capital) - 基础设施、生产资料、住房
4. 金融资本 (Financial Capital)- 储蓄、信贷、收入流
5. 社会资本 (Social Capital)   - 网络、信任、互助

【脆弱性语境】
- 趋势：人口变化、经济周期
- 冲击：健康冲击、失业、自然灾害
- 季节性：农业周期
""")

# ============================================================
# 二、变量-理论映射
# ============================================================
print("\n" + "=" * 70)
print("二、变量-理论映射")
print("=" * 70)

# 创建变量映射表
variable_mapping = pd.DataFrame({
    '理论维度': [
        # 人力资本
        '人力资本', '人力资本', '人力资本', '人力资本', '人力资本',
        # 自然资本
        '自然资本',
        # 物质资本
        '物质资本', '物质资本',
        # 金融资本
        '金融资本', '金融资本', '金融资本', '金融资本',
        # 社会资本
        '社会资本', '社会资本',
        # 脆弱性
        '脆弱性', '脆弱性', '脆弱性', '脆弱性', '脆弱性',
        # 外部冲击
        '外部冲击', '外部冲击', '外部冲击'
    ],
    '变量名': [
        # 人力资本
        'avg_education', 'avg_health', 'has_chronic', 'medical_ratio', 'avg_age',
        # 自然资本
        'province',
        # 物质资本
        'asset_log', 'familysize',
        # 金融资本
        'debt_ratio', 'transfer_ratio', 'pension_rate', 'has_dibao',
        # 社会资本
        'familysize', 'has_dibao',  # 家庭规模和低保也反映社会支持
        # 脆弱性
        'income_stability', 'income_growth_18_20', 'income_growth_20_22', 'income_growth_total', 'non_wage_dependency',
        # 外部冲击
        'has_severe_health_shock', 'labor_participation_rate', 'school_age_ratio'
    ],
    '变量描述': [
        # 人力资本
        '平均教育年限', '自评健康均值', '有慢性病患者', '医疗支出占比', '平均年龄',
        # 自然资本
        '省份（地域资源禀赋）',
        # 物质资本
        '资产对数', '家庭规模',
        # 金融资本
        '负债率', '转移收入占比', '养老保险覆盖率', '享受低保',
        # 社会资本
        '家庭规模（劳动力池）', '低保（社会救助）',
        # 脆弱性
        '收入稳定性', '收入增长率18-20', '收入增长率20-22', '总收入增长率', '非工资依赖度',
        # 外部冲击
        '重大健康冲击', '劳动参与率', '学龄人口比例'
    ],
    '理论依据': [
        # 人力资本 - Sen能力理论
        '教育能力：人力资本投资（Becker, 1964）',
        '健康能力：健康资本（Grossman, 1972）',
        '健康冲击：疾病导致的劳动力损失',
        '医疗负担：健康支出的贫困效应',
        '生命周期：年龄与劳动能力关系',
        # 自然资本 - 资源禀赋理论
        '地域差异：资源禀赋与经济发展（Sachs, 2001）',
        # 物质资本 - 资产贫困理论
        '资产缓冲：资产对贫困的缓冲作用（Carter & Barrett, 2006）',
        '劳动力供给：家庭规模与劳动力',
        # 金融资本 - 金融可及性理论
        '负债压力：债务对家庭的负担',
        '转移依赖：转移收入占比反映自生能力',
        '社会保障：养老保险的防护作用',
        '社会救助：低保的兜底作用',
        # 社会资本 - 社会排斥理论
        '家庭网络：家庭内部的互助能力',
        '制度支持：政府转移支付的保障作用',
        # 脆弱性 - 贫困脆弱性理论
        '收入波动：波动越大越脆弱（Chaudhuri, 2002）',
        '收入动态：收入变化趋势',
        '收入动态：近期收入变化',
        '收入动态：长期收入增长',
        '结构脆弱：非工资收入依赖度高',
        # 外部冲击 - 风险理论
        '健康风险：疾病导致的收入损失',
        '就业风险：工资收入的稳定性',
        '教育负担：子女教育的经济压力'
    ]
})

print(variable_mapping.to_string(index=False))

# 保存映射表
variable_mapping.to_csv(OUTPUT_PATH + 'analysis/variable_theory_mapping.csv',
                        index=False, encoding='utf-8-sig')
print(f"\n保存：{OUTPUT_PATH}analysis/variable_theory_mapping.csv")

# ============================================================
# 三、研究假设（理论推导）
# ============================================================
print("\n" + "=" * 70)
print("三、研究假设（基于理论推导）")
print("=" * 70)

hypotheses = """
【假设1】人力资本假设（基于Sen能力理论）
  - H1a: 教育水平与返贫风险负相关（教育提升就业能力）
  - H1b: 健康状况与返贫风险负相关（健康影响劳动能力）
  - 理论依据：Sen(1999)认为贫困是基本能力的剥夺，教育和健康是核心能力

【假设2】资本缓冲假设（基于资产贫困理论）
  - H2: 家庭资产与返贫风险负相关
  - 理论依据：Carter & Barrett(2006)资产贫困理论，资产是应对冲击的缓冲

【假设3】收入动态假设（基于贫困脆弱性理论）
  - H3a: 收入稳定性与返贫风险负相关
  - H3b: 收入增长率与返贫风险负相关
  - 理论依据：Chaudhuri(2002)贫困脆弱性框架，收入波动是脆弱性核心

【假设4】政策效应假设（基于社会保护理论）
  - H4: 社会保障（低保、养老保险）与返贫风险负相关
  - 理论依据：社会保护理论的"防护垫"效应

【假设5】风险冲击假设（基于风险理论）
  - H5: 健康冲击正向影响返贫风险
  - 理论依据：健康冲击是返贫的首要原因（约40%因病返贫）

【理论贡献】
  - 发现收入增长率比健康因素更重要，揭示了"健康→收入能力→贫困"的中介路径
  - 中介效应分析表明，收入增长率中介了健康对贫困29%的效应
  - 这意味着：健康问题通过削弱收入能力间接导致返贫
"""
print(hypotheses)

# 保存假设
with open(OUTPUT_PATH + 'analysis/research_hypotheses.md', 'w', encoding='utf-8') as f:
    f.write("# 研究假设与理论推导\n\n")
    f.write("## 理论框架：可持续生计框架（SLF）\n\n")
    f.write("基于Chambers & Conway(1992)和DFID(1999)的可持续生计框架，")
    f.write("结合Sen(1999)的能力贫困理论，构建返贫风险分析框架。\n\n")
    f.write("## 研究假设\n\n")
    f.write(hypotheses)

print(f"保存：{OUTPUT_PATH}analysis/research_hypotheses.md")

# ============================================================
# 四、绘制理论框架图
# ============================================================
print("\n" + "=" * 70)
print("四、绘制理论框架图")
print("=" * 70)

fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

# 标题
ax.text(7, 9.5, '返贫风险预警理论框架', fontsize=16, ha='center', fontweight='bold')
ax.text(7, 9.1, '基于可持续生计框架（SLF）', fontsize=12, ha='center', color='gray')

# 五类资本（左侧）- 使用FancyBboxPatch
from matplotlib.patches import FancyBboxPatch
capital_box_style = dict(boxstyle="round,pad=0.02", facecolor='#E3F2FD', edgecolor='#1976D2', linewidth=1.5)
ax.text(2, 7.5, '五类资本', fontsize=12, ha='center', fontweight='bold', color='#1976D2')
capitals = [
    ('人力资本', '教育、健康、年龄'),
    ('自然资本', '地域资源禀赋'),
    ('物质资本', '资产、住房'),
    ('金融资本', '收入、负债、储蓄'),
    ('社会资本', '网络、互助、保障')
]
for i, (cap, desc) in enumerate(capitals):
    y = 6.8 - i * 0.8
    ax.add_patch(FancyBboxPatch((0.5, y-0.25), 3, 0.5, **capital_box_style))
    ax.text(2, y, f'{cap}', fontsize=10, ha='center', va='center', fontweight='bold')
    ax.text(2, y-0.15, desc, fontsize=8, ha='center', va='top', color='gray')

# 脆弱性与冲击（中间）
shock_box_style = dict(boxstyle="round,pad=0.02", facecolor='#FFF3E0', edgecolor='#F57C00', linewidth=1.5)
ax.text(7, 7.5, '脆弱性语境', fontsize=12, ha='center', fontweight='bold', color='#F57C00')
shocks = [
    ('收入波动', '收入稳定性低'),
    ('健康冲击', '重大疾病'),
    ('就业冲击', '劳动参与率下降'),
    ('教育负担', '学龄人口比例高')
]
for i, (shock, desc) in enumerate(shocks):
    y = 6.8 - i * 0.8
    ax.add_patch(FancyBboxPatch((5.5, y-0.25), 3, 0.5, **shock_box_style))
    ax.text(7, y, f'{shock}', fontsize=10, ha='center', va='center', fontweight='bold')
    ax.text(7, y-0.15, desc, fontsize=8, ha='center', va='top', color='gray')

# 结果（右侧）
result_box_style = dict(boxstyle="round,pad=0.02", facecolor='#FFEBEE', edgecolor='#D32F2F', linewidth=1.5)
ax.text(12, 7.5, '返贫风险', fontsize=12, ha='center', fontweight='bold', color='#D32F2F')
results = [
    ('高风险', '返贫率 > 60%'),
    ('中风险', '返贫率 30-60%'),
    ('低风险', '返贫率 < 30%')
]
for i, (risk, desc) in enumerate(results):
    y = 6.8 - i * 1.2
    ax.add_patch(FancyBboxPatch((10.5, y-0.25), 3, 0.6, **result_box_style))
    ax.text(12, y, f'{risk}', fontsize=10, ha='center', va='center', fontweight='bold')
    ax.text(12, y-0.15, desc, fontsize=8, ha='center', va='top', color='gray')

# 箭头
arrow_props = dict(arrowstyle='->', color='gray', lw=2)
ax.annotate('', xy=(5.3, 5), xytext=(3.7, 5), arrowprops=arrow_props)
ax.annotate('', xy=(10.3, 5), xytext=(8.7, 5), arrowprops=arrow_props)

# 理论标签
ax.text(4.5, 5.3, '转化为', fontsize=9, ha='center', color='gray')
ax.text(9.5, 5.3, '导致', fontsize=9, ha='center', color='gray')

# 底部：政策建议
policy_box_style = dict(boxstyle="round,pad=0.02", facecolor='#E8F5E9', edgecolor='#388E3C', linewidth=1.5)
ax.add_patch(FancyBboxPatch((1, 1), 12, 2.5, **policy_box_style))
ax.text(7, 3, '政策建议（基于理论）', fontsize=12, ha='center', fontweight='bold', color='#388E3C')
ax.text(7, 2.5, '1. 动态监测收入变化（收入增长率是最重要预测因子）', fontsize=10, ha='center')
ax.text(7, 2.1, '2. 分级干预：高风险立即介入，中风险季度走访', fontsize=10, ha='center')
ax.text(7, 1.7, '3. 健康保护：关注健康对收入能力的影响路径', fontsize=10, ha='center')
ax.text(7, 1.3, '4. 能力建设：提升人力资本（教育、技能培训）', fontsize=10, ha='center')

plt.tight_layout()
plt.savefig(OUTPUT_PATH + 'figures/theory_framework.png', dpi=300, bbox_inches='tight')
print(f"保存：{OUTPUT_PATH}figures/theory_framework.png")
plt.close()

# ============================================================
# 五、完成
# ============================================================
print("\n" + "=" * 70)
print("理论框架构建完成！")
print("=" * 70)
print("\n输出文件：")
print(f"  1. {OUTPUT_PATH}analysis/variable_theory_mapping.csv")
print(f"  2. {OUTPUT_PATH}analysis/research_hypotheses.md")
print(f"  3. {OUTPUT_PATH}figures/theory_framework.png")
print("\n下一步：")
print("  1. 在论文中引用理论框架")
print("  2. 确保每个变量都有理论依据")
print("  3. 讨论部分回扣理论假设")
