# -*- coding: utf-8 -*-
"""
lhw_run_fits.py — 对 LHW 短名单逐点生成全套剖面（服务器端，需 torch）

读取 screen_lhw_shots.py 产出的 paper_results/_lhw_shortlist.json，
对每个 (shot, time) 调用 run_all_fits.process_time_point() 生成：
  paper_results/{shot}/{time_dir}/
    metadata.json + raw/ + profiles/{mtanh,nn,lstm,cnn,cnn_deeponet,transformer}_*.npz

用法（服务器，torch 需过滤 HPC SDK 的 LD_LIBRARY_PATH）:
  env LD_LIBRARY_PATH=$LD_CLEAN python3 paper/lhw_run_fits.py

之后仍须运行 python3 paper/fetch_lhw_data.py 取 gfile + 功率。
"""

import os
import sys
import json

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from run_all_fits import process_time_point, format_time_dir  # 复用完整管线


def main():
    shortlist_path = os.path.join(SCRIPT_DIR, 'paper_results', '_lhw_shortlist.json')
    if not os.path.exists(shortlist_path):
        print(f'未找到短名单 {shortlist_path}，请先运行 screen_lhw_shots.py')
        sys.exit(1)
    with open(shortlist_path) as f:
        shortlist = json.load(f)

    print(f'处理 {len(shortlist)} 个时间点')
    ok, fail = 0, 0
    for i, d in enumerate(shortlist):
        shot, time_val = int(d['shot']), float(d['time'])
        print(f"\n[{i+1}/{len(shortlist)}] Shot {shot} @ {time_val:.4f}s")
        try:
            stats = process_time_point(shot, time_val)
            if stats:
                ok += 1
                print(f'  OK mode={stats["plasma_mode"]} H98={stats["h98"]}')
            else:
                fail += 1
                print('  SKIP（readmds 失败或无有效诊断数据）')
        except Exception as e:
            fail += 1
            print(f'  FAIL: {e}')

    print(f'\n完成: {ok} 成功 / {fail} 失败')


if __name__ == '__main__':
    main()
