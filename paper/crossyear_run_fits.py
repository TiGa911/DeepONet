# -*- coding: utf-8 -*-
"""
crossyear_run_fits.py — 对跨年份短名单逐点生成全套剖面（服务器端，需 torch）

读取 screen_crossyear_shots.py 产出的 paper_results/_crossyear_shortlist.json，
对每个 (shot, time)（混合炮两侧各至多 3 个 / 单侧炮至多 6 个）调用
run_all_fits.process_time_point() 生成：
  paper_results/{shot}/{time_dir}/
    metadata.json + raw/ + profiles/{mtanh,nn,lstm,cnn,cnn_deeponet,transformer}_*.npz

用法（服务器，torch 需过滤 HPC SDK 的 LD_LIBRARY_PATH）:
  env LD_LIBRARY_PATH=$LD_CLEAN python3 paper/crossyear_run_fits.py
"""

import os
import sys
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from run_all_fits import process_time_point  # 复用完整管线


def main():
    shortlist_path = os.path.join(SCRIPT_DIR, 'paper_results', '_crossyear_shortlist.json')
    if not os.path.exists(shortlist_path):
        print(f'未找到短名单 {shortlist_path}，请先运行 screen_crossyear_shots.py')
        sys.exit(1)
    with open(shortlist_path) as f:
        data = json.load(f)

    shots = data.get('shots', [])
    # 展平为 (shot, time, side) 列表：混合炮两侧各至多 3 个，单侧炮至多 6 个
    tasks = []
    for d in shots:
        shot = int(d['shot'])
        for t in d.get('ts_lo', [])[:3]:
            tasks.append((shot, float(t), 'L'))
        for t in d.get('ts_hi', [])[:3]:
            tasks.append((shot, float(t), 'H'))
        for t in d.get('ts_any', [])[:6]:
            tasks.append((shot, float(t), 'any'))

    print(f'处理 {len(tasks)} 个时间点（{len(shots)} 炮）')
    ok, fail = 0, 0
    for i, (shot, time_val, side) in enumerate(tasks):
        print(f"\n[{i+1}/{len(tasks)}] Shot {shot} @ {time_val:.3f}s (期望 {side} 侧)")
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
