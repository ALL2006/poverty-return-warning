# -*- coding: utf-8 -*-
"""
主运行脚本 - 执行所有优化分析
================================
按顺序运行所有优化脚本
作者：研究团队
日期：2026-03-25
"""

import os
import sys
import subprocess
import time

BASE_PATH = "E:/工作区/全国大学生统计建模大赛/"
CODE_PATH = BASE_PATH + "code/"

print("=" * 80)
print("Running All Optimization Scripts")
print("=" * 80)

scripts = [
    ("15_fix_unemployment_variable.py", "修复失业率变量"),
    ("14_comprehensive_optimization.py", "综合优化分析"),
    ("16_deep_analysis_income_vs_health.py", "收入vs健康深入分析")
]

results = []

for script_name, description in scripts:
    print(f"\n{'=' * 80}")
    print(f"Running: {description}")
    print(f"Script: {script_name}")
    print(f"{'=' * 80}")

    start_time = time.time()

    try:
        result = subprocess.run(
            [sys.executable, CODE_PATH + script_name],
            capture_output=True,
            text=True,
            timeout=600,  # 10分钟超时
            encoding='utf-8',
            errors='replace'
        )

        elapsed_time = time.time() - start_time

        if result.returncode == 0:
            print(f"\n✓ Success! (Time: {elapsed_time:.1f}s)")
            results.append({
                'script': script_name,
                'description': description,
                'status': 'Success',
                'time': elapsed_time
            })
            # 打印部分输出
            output_lines = result.stdout.split('\n')
            if len(output_lines) > 50:
                print("\nOutput (first 30 lines):")
                print('\n'.join(output_lines[:30]))
                print(f"\n... ({len(output_lines) - 50} lines omitted) ...")
                print("\nOutput (last 20 lines):")
                print('\n'.join(output_lines[-20:]))
            else:
                print(result.stdout)
        else:
            print(f"\n✗ Failed! (Time: {elapsed_time:.1f}s)")
            print(f"Error: {result.stderr}")
            results.append({
                'script': script_name,
                'description': description,
                'status': 'Failed',
                'time': elapsed_time,
                'error': result.stderr
            })

    except subprocess.TimeoutExpired:
        elapsed_time = time.time() - start_time
        print(f"\n✗ Timeout! (>{elapsed_time:.1f}s)")
        results.append({
            'script': script_name,
            'description': description,
            'status': 'Timeout',
            'time': elapsed_time
        })

    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"\n✗ Error: {str(e)}")
        results.append({
            'script': script_name,
            'description': description,
            'status': 'Error',
            'time': elapsed_time,
            'error': str(e)
        })

# 打印总结
print("\n" + "=" * 80)
print("Execution Summary")
print("=" * 80)

for r in results:
    status_symbol = "✓" if r['status'] == 'Success' else "✗"
    print(f"{status_symbol} {r['description']}: {r['status']} ({r['time']:.1f}s)")

success_count = sum(1 for r in results if r['status'] == 'Success')
print(f"\nTotal: {success_count}/{len(results)} scripts completed successfully")

print("\n" + "=" * 80)
