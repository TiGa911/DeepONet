# -*- coding: utf-8 -*-
"""
fetch_dalpha.py — 为 7 炮测试集拉取 Dα 信号（L/H 模式分类的独立物理验证参照）

Dα 突降是 EAST 上 L→H 转换的标准判据（H→L 回切时 Dα 回升）。
本脚本对每个测试炮探测多个候选 (tree, signal) 组合，按
时间基覆盖 / 采样率 / 信噪比排序，保存最优迹为 NPZ。

用法（在服务器上运行，需 MDSplus）:
  python3 paper/fetch_dalpha.py --shots 156005 156010 156100 156400 156900 158100 158500 \
      --output ./paper/paper_results/dalpha

输出:
  {shot}_dalpha.npz   — 字段 t, signal, tree, signal_name, h98_t, h98（H98 迹，若可用）
  fetch_status.json   — 逐炮探测结果与失败原因
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

try:
    from MDSplus.connection import Connection
    HAS_MDS = True
except ImportError:
    HAS_MDS = False

# 候选 (server, tree, signal) 三元组：按经验优先级排列，逐个 try/except 探测。
# EAST 主机工程信号（\PLHI2 等）在 202.127.204.12 的 EAST 树；
# 诊断信号（TS/energy_east 等）在 202.127.204.42。Dα 优先试 204.12。
CANDIDATES = [
    ('202.127.204.12', 'EAST', r'\Dalpha'),
    ('202.127.204.12', 'EAST', r'\dalpha'),
    ('202.127.204.12', 'EAST', r'\DA1'),
    ('202.127.204.12', 'EAST', r'\DA'),
    ('202.127.204.12', 'east_1', r'\Dalpha'),
    ('202.127.204.12', 'EAST', r'\D_alpha'),
    ('202.127.204.12', 'EAST', r'\Dalpha_divertor'),
    ('202.127.204.42', 'analysis', r'\Dalpha'),
    ('202.127.204.42', 'analysis', r'\DA1'),
    ('202.127.204.42', 'EM_EAST', r'\Dalpha'),
]

DEFAULT_SERVERS = ['202.127.204.12', '202.127.204.42']


def probe_signal(conn, shot, tree, signal):
    """尝试读取一个 (tree, signal)，返回 (t, y) 或 None。"""
    try:
        conn.openTree(tree, shot)
        t = conn.get(f'dim_of({signal})').data()
        y = conn.get(f'data({signal})').data()
        conn.closeTree(tree, shot)
        t = np.asarray(t, dtype=np.float64).flatten()
        y = np.asarray(y, dtype=np.float64).flatten()
        if t.size < 10 or y.size != t.size:
            return None
        if not np.isfinite(y).any():
            return None
        return t, y
    except Exception:
        try:
            conn.closeTree(tree, shot)
        except Exception:
            pass
        return None


def score_trace(t, y, t_start, t_end):
    """按覆盖/采样率/信噪比给迹打分（越高越好）。"""
    if t.size < 10:
        return -1.0
    # 时间基单调性与覆盖
    mono = float(np.all(np.diff(t) > 0))
    span = (t[-1] - t[0]) if t.size > 1 else 0.0
    dt_med = float(np.median(np.diff(t))) if t.size > 1 else np.inf
    # 覆盖 TS 窗口的比例
    cover = float(np.clip((min(t[-1], t_end) - max(t[0], t_start)) / max(t_end - t_start, 1e-9), 0, 1))
    # 信噪比：相对波动幅度
    y_med = float(np.median(y))
    noise = float(np.median(np.abs(np.diff(y)))) if y.size > 1 else np.inf
    snr = abs(y_med) / max(noise, 1e-12) if noise > 0 else 0.0
    # 采样率足够（要求中位 dt < 20 ms，能分辨转换沿）
    rate_ok = 1.0 if dt_med < 0.02 else (0.5 if dt_med < 0.1 else 0.0)
    return cover * 10.0 + rate_ok * 3.0 + mono * 2.0 + min(snr, 10.0) * 0.1 + min(span, 20.0) * 0.1


def fetch_h98_trace(conn, shot):
    """顺带拉取 H98(t) 迹（转换标注交叉核对用）。"""
    try:
        conn.openTree('energy_east', shot)
        t = conn.get(r'dim_of(\H98_MHD)').data()
        y = conn.get(r'data(\H98_MHD)').data()
        conn.closeTree('energy_east', shot)
        return (np.asarray(t, dtype=np.float64).flatten(),
                np.asarray(y, dtype=np.float64).flatten())
    except Exception:
        try:
            conn.closeTree('energy_east', shot)
        except Exception:
            pass
        return None


def main():
    parser = argparse.ArgumentParser(description='拉取测试炮 Dα 信号')
    parser.add_argument('--shots', type=int, nargs='+', required=True,
                        help='测试炮号列表')
    parser.add_argument('--output', type=str, default='./paper/paper_results/dalpha',
                        help='输出目录')
    parser.add_argument('--t-start', type=float, default=0.0,
                        help='关注时间窗起点（秒）')
    parser.add_argument('--t-end', type=float, default=120.0,
                        help='关注时间窗终点（秒）')
    parser.add_argument('--servers', type=str, nargs='+', default=DEFAULT_SERVERS,
                        help='探测的 MDSplus 服务器（默认 204.12 与 204.42）')
    args = parser.parse_args()

    if not HAS_MDS:
        print("错误: MDSplus 不可用。请在服务器上运行此脚本。")
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 每个服务器一个连接（探测时按 server 复用）
    conns = {}
    for server in args.servers:
        try:
            conns[server] = Connection(server)
        except Exception as e:
            print(f"[WARN] 无法连接 {server}: {e}")
    status = {}

    for shot in args.shots:
        print(f"\n=== shot {shot} ===")
        best = None  # (score, t, y, server, tree, signal)
        for server, tree, signal in CANDIDATES:
            if server not in conns:
                continue
            res = probe_signal(conns[server], shot, tree, signal)
            if res is None:
                continue
            t, y = res
            score = score_trace(t, y, args.t_start, args.t_end)
            print(f"  [{server}] {tree}\\{signal}: n={t.size}, "
                  f"span={t[-1]-t[0]:.0f}s, "
                  f"dt_med={np.median(np.diff(t))*1e3:.2f}ms, score={score:.2f}")
            if score > 0 and (best is None or score > best[0]):
                best = (score, t, y, server, tree, signal)

        if best is None:
            print(f"  [FAIL] 无可用 Dα 信号")
            status[shot] = {'ok': False, 'reason': 'no valid candidate'}
            continue

        score, t, y, server, tree, signal = best
        # 截取关注窗口
        m = (t >= args.t_start - 1.0) & (t <= args.t_end + 1.0)
        t, y = t[m], y[m]

        # H98 迹在诊断服务器 204.42 的 energy_east 树
        h98_conn = conns.get('202.127.204.42')
        h98 = fetch_h98_trace(h98_conn, shot) if h98_conn else None
        np.savez(os.path.join(out_dir, f'{shot}_dalpha.npz'),
                 t=t, signal=y, tree=tree, signal_name=signal,
                 h98_t=(h98[0] if h98 else np.array([])),
                 h98=(h98[1] if h98 else np.array([])))
        print(f"  [OK] 最优: [{server}] {tree}\\{signal}, score={score:.2f}, "
              f"保存 {shot}_dalpha.npz")
        status[shot] = {'ok': True, 'server': server, 'tree': tree,
                        'signal_name': signal,
                        'score': float(score), 'n_points': int(t.size),
                        'h98_available': h98 is not None}

    with open(os.path.join(out_dir, 'fetch_status.json'), 'w') as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    print(f"\n状态已保存: {out_dir}/fetch_status.json")
    n_ok = sum(1 for s in status.values() if s.get('ok'))
    print(f"成功 {n_ok}/{len(args.shots)} 炮")


if __name__ == '__main__':
    main()
