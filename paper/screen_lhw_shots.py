# -*- coding: utf-8 -*-
"""
screen_lhw_shots.py — 扫描炮号范围，筛选 LHW 注入且 TS 可用的时间点（服务器端）

v2（2026-12-17）修正：候选时刻必须同时满足
  ① 净 LHW 功率 net = PLHI2 - PLHR2 > min_kw（EAST 树，204.12）
  ② 落在 TS 采样时刻 ±tol 内（TS_EAST 树，204.42）——避免剖面时刻与功率时刻错位
并加入功率服务器连接重试（此前存在间歇性 login 失败）。

用法（服务器，无需 torch）:
  python3 paper/screen_lhw_shots.py --range 156000-159000 --min-kw 300 \
      --per-shot 2 --max-shots 12

输出:
  paper_results/_lhw_shortlist.json   [{shot, time, p_kw}, ...]
  控制台打印汇总表
"""

import os
import sys
import json
import argparse

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from MDSplus.connection import Connection

POWER_SERVER = '202.127.204.12'
DIAG_SERVER = '202.127.204.42'
EXCLUDE_SHOTS = {156005, 156010, 156100, 156400, 156900, 158100, 158500}  # 测试集


def read_net_power(shot, n_retry=3):
    """读取整炮净 LH 功率时间迹 net(t) = PLHI2(t) - PLHR2(t)（kW），带重试。"""
    last = None
    for _ in range(n_retry):
        try:
            conn = Connection(POWER_SERVER)
            conn.openTree('EAST', shot)
            plhi2 = np.asarray(conn.get(r'data(\PLHI2)').data(),
                               dtype=np.float64).flatten()
            t_hi = np.asarray(conn.get(r'dim_of(\PLHI2)').data(),
                              dtype=np.float64).flatten()
            net = plhi2.copy()
            try:
                plhr2 = np.asarray(conn.get(r'data(\PLHR2)').data(),
                                   dtype=np.float64).flatten()
                t_lo = np.asarray(conn.get(r'dim_of(\PLHR2)').data(),
                                  dtype=np.float64).flatten()
                net = net - np.interp(t_hi, t_lo, plhr2)
            except Exception:
                pass  # PLHR2 缺失时仅用 PLHI2
            conn.closeTree('EAST', shot)
            return t_hi, net
        except Exception as e:
            last = e
    raise RuntimeError(str(last))


def read_ts_times(shot):
    """读取 TS 采样时刻列表（TS_EAST 树，204.42）。"""
    conn = Connection(DIAG_SERVER)
    conn.openTree('TS_EAST', shot)
    try:
        t = np.asarray(conn.get(r'dim_of(\Te_coreTS)').data(),
                       dtype=np.float64).flatten()
        t = t[np.isfinite(t)]
        t = t[(t > 0.5) & (t < 1000)]  # 剔除明显异常的读取值
    finally:
        conn.closeTree('TS_EAST', shot)
    return t


def pick_times(t_pow, net, t_ts, min_kw, per_shot, tol=0.2,
               min_sep_s=1.0):
    """候选 = TS 时刻中落在功率开启段内者；每炮选功率最高的 up to per_shot 个。"""
    if len(t_pow) == 0 or len(t_ts) == 0:
        return []
    # 功率迹线性插值到 TS 时刻
    net_at_ts = np.interp(t_ts, t_pow, net)
    cand = [(float(net_at_ts[i]), float(t_ts[i]))
            for i in range(len(t_ts))
            if net_at_ts[i] > min_kw]
    cand.sort(reverse=True)
    chosen = []
    for p_kw, t_k in cand:
        if len(chosen) >= per_shot:
            break
        if any(abs(t_k - c[1]) < min_sep_s for c in chosen):
            continue
        chosen.append((p_kw, t_k))
    return chosen


def main():
    parser = argparse.ArgumentParser(description='筛选 LHW 注入且 TS 可用的时间点')
    parser.add_argument('--range', type=str, default='156000-159000',
                        help='炮号范围，如 156000-159000')
    parser.add_argument('--min-kw', type=float, default=300.0)
    parser.add_argument('--per-shot', type=int, default=2)
    parser.add_argument('--max-shots', type=int, default=12)
    parser.add_argument('--shots', type=str, default=None,
                        help='显式炮号列表（逗号分隔），覆盖 --range')
    args = parser.parse_args()

    if args.shots:
        shots = [int(s) for s in args.shots.replace(' ', '').split(',') if s]
    else:
        lo, hi = [int(x) for x in args.range.split('-')]
        shots = list(range(lo, hi + 1))
    shots = [s for s in shots if s not in EXCLUDE_SHOTS]

    shortlist = []
    print(f'扫描 {len(shots)} 炮（范围 {args.range}，min_kw={args.min_kw}）...')
    for shot in shots:
        try:
            t_pow, net = read_net_power(shot)
        except Exception as e:
            continue  # 功率树不可用/连接失败，静默跳过
        try:
            t_ts = read_ts_times(shot)
        except Exception:
            continue  # TS 树不可用
        if len(t_ts) == 0:
            continue
        picks = pick_times(t_pow, net, t_ts, args.min_kw, args.per_shot)
        if not picks:
            continue
        print(f'  {shot}: 选中 {len(picks)} 个时刻（TS 对齐）')
        for p_kw, t_k in picks:
            shortlist.append({'shot': shot, 'time': t_k, 'p_kw': round(p_kw, 1)})
        if len({s['shot'] for s in shortlist}) >= args.max_shots:
            break

    shortlist.sort(key=lambda d: -d['p_kw'])
    out_path = os.path.join(SCRIPT_DIR, 'paper_results', '_lhw_shortlist.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(shortlist, f, indent=2)
    print(f'\n短名单: {len(shortlist)} 个时间点 -> {out_path}')
    for d in shortlist:
        print(f"  {d['shot']} @ {d['time']:.4f}s ({d['p_kw']:.0f} kW)")


if __name__ == '__main__':
    main()
