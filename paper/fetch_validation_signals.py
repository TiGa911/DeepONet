# -*- coding: utf-8 -*-
"""
fetch_validation_signals.py — 大规模独立参照验证的信号抓取（2026-12-22）

从 h98_index.csv 抽样 30 炮（H 模为主 20 + 纯 L 6 + 边界 4），批量抓取
BOLO3 / SXR10D / CIIIL3（EAST 树）+ PRADTOT_BOLO（analysis 树）+ H98_MHD 参照，
落盘 npz。本地随后在数百个样本点上检验信号与 H98 标签的一致性。

用法（服务器）:
  export PYTHONPATH=/usr/local/mdsplus/python
  python3 paper/fetch_validation_signals.py
"""

import os
import csv
import sys
import time
import re
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

try:
    from MDSplus.connection import Connection
    HAS_MDS = True
except ImportError:
    HAS_MDS = False

H98_CSV = os.path.join(SCRIPT_DIR, '..', 'profile_nn_data', 'h98_index.csv')
OUT = os.path.join(SCRIPT_DIR, 'paper_results', 'mode_signal_probe', 'bulk')
SIGNALS = [('EAST', 'BOLO3', '202.127.204.12'),
           ('EAST', 'SXR10D', '202.127.204.12'),
           ('EAST', 'CIIIL3', '202.127.204.12'),
           ('analysis', 'PRADTOT_BOLO', '202.127.204.42')]
N_H, N_L, N_BOUNDARY = 20, 6, 4


def sample_shots():
    """按 H98 峰值分层抽样炮号。"""
    shots = {}
    with open(H98_CSV) as f:
        for row in csv.DictReader(f):
            s = int(row['shot'])
            h = float(row['h98'])
            shots.setdefault(s, []).append(h)
    h_max = {s: max(v) for s, v in shots.items()}
    h_s = sorted([s for s, v in h_max.items() if v > 1.0], key=lambda s: -h_max[s])
    l_s = sorted([s for s, v in h_max.items() if 0 < v < 0.7])
    b_s = sorted([s for s, v in h_max.items() if 0.7 <= v <= 1.0])
    sel = h_s[:N_H] + l_s[:N_L] + b_s[:N_BOUNDARY]
    print(f'H 模炮 {len(h_s)} 选 {min(N_H, len(h_s))}；L 模炮 {len(l_s)} 选 {min(N_L, len(l_s))}；'
          f'边界炮 {len(b_s)} 选 {min(N_BOUNDARY, len(b_s))}')
    return sel, h_max


def connect_retry(server, retries=5, wait=10):
    """带重试的连接（204.12 间歇性失败，已知问题）。"""
    for i in range(retries):
        try:
            conn = Connection(server)
            return conn
        except Exception as e:
            print(f'  连接 {server} 失败（第 {i+1}/{retries} 次）: {e}；{wait}s 后重试', flush=True)
            time.sleep(wait)
    return None


def fetch(conn, tree, sig, shot, max_pts=200000):
    try:
        conn.openTree(tree, shot)
        t = np.asarray(conn.get(f'dim_of({sig})').data(), dtype=np.float64)
        y = np.asarray(conn.get(f'data({sig})').data(), dtype=np.float64)
        conn.closeTree(tree, shot)
        ok = np.isfinite(t) & np.isfinite(y)
        t, y = t[ok], y[ok]
        if len(t) > max_pts:
            idx = np.linspace(0, len(t) - 1, max_pts).astype(int)
            t, y = t[idx], y[idx]
        return t, y
    except Exception:
        try:
            conn.closeTree(tree, shot)
        except Exception:
            pass
        return None


def main():
    if not HAS_MDS:
        print('错误: MDSplus 不可用')
        sys.exit(1)
    os.makedirs(OUT, exist_ok=True)
    sel, h_max = sample_shots()

    print('连接 202.127.204.12 ...', flush=True)
    conn12 = connect_retry('202.127.204.12')
    print('连接 202.127.204.42 ...', flush=True)
    conn42 = connect_retry('202.127.204.42')
    if conn12 is None or conn42 is None:
        print('连接失败，退出（可稍后重跑；已完成炮会跳过重抓）', flush=True)
        sys.exit(1)

    manifest = []
    for shot in sel:
        print(f'\nshot {shot} (H98max={h_max[shot]:.2f})', flush=True)
        for tree, name, server in SIGNALS + [('energy_east', 'H98_MHD', '202.127.204.42')]:
            conn = conn12 if server == '202.127.204.12' else conn42
            fname = f'shot{shot}_{tree}_{name}.npz'
            fpath = os.path.join(OUT, fname)
            if os.path.exists(fpath):
                print(f'  = {name:16s} 已存在，跳过', flush=True)
                continue
            tr = None
            for attempt in range(3):  # 单信号重试（连接中断后重连）
                if tr is None and attempt > 0:
                    print(f'  重连 {server}（第 {attempt+1} 次尝试）', flush=True)
                    conn = connect_retry(server, retries=2, wait=5)
                    if conn is None:
                        break
                tr = fetch(conn, tree, f'\\{name}', shot)
                if tr is not None:
                    break
                time.sleep(5)
            if tr is None:
                print(f'  ✗ {name}（多次尝试失败）', flush=True)
                continue
            t, y = tr
            np.savez(fpath, time=t, signal=y)
            manifest.append({'shot': shot, 'tree': tree, 'signal': name,
                             'file': fname, 'n': len(t),
                             'h98max': f'{h_max[shot]:.3f}'})
            print(f'  ✓ {name:16s} n={len(t):7d}', flush=True)
    with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['shot', 'tree', 'signal', 'file', 'n', 'h98max'])
        w.writeheader()
        w.writerows(manifest)
    print(f'\n完成: {len(manifest)} 个迹 → {OUT}')


if __name__ == '__main__':
    main()
