# -*- coding: utf-8 -*-
"""
screen_mixed_mode_shots.py — 筛选含 L-H 转换的留出炮（补充混合模式测试样本，2026-12-28）

目的：为"分类器 vs SXR 独立通道"交叉验证扩充混合模式测试样本。
判据：
  1) H98(t)（energy_east\\H98_MHD）跨越 0.7 阈值（炮内既有 H 段又有 L 段）；
  2) 阈值两侧各有 >=2 个 TS 采样时刻（\Te_coreTS 的 dim_of），保证两侧可生成剖面；
  3) 排除训练炮（70k-149k）与现有测试 7 炮（156005/156010/156100/156400/
     156900/158100/158500）以及 LHW 已用留出炮（156017/156021/156083/
     156126-156129/156348/156350-156353）；
  4) 顺带抓取 EAST\\SXR10D 迹存入 shortlist 目录，供取回分析。

输出：paper_results/_mixed_mode_shortlist.json（shot/time 列表 + H98 两侧时刻）

用法（服务器）:
  export PYTHONPATH=/usr/local/mdsplus/python
  python3 paper/screen_mixed_mode_shots.py --shot-start 150000 --shot-end 160000 --max-shots 15
"""

import os
import sys
import json
import time
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

try:
    from MDSplus.connection import Connection
    HAS_MDS = True
except ImportError:
    HAS_MDS = False

EXCLUDE = {156005, 156010, 156100, 156400, 156900, 158100, 158500,
           156017, 156021, 156083, 156126, 156127, 156128, 156129,
           156348, 156350, 156351, 156352, 156353}

OUT_DIR = os.path.join(SCRIPT_DIR, 'paper_results', 'mixed_mode_probe')
SHORTLIST = os.path.join(SCRIPT_DIR, 'paper_results', '_mixed_mode_shortlist.json')


def connect_retry(server, retries=5, wait=10):
    for i in range(retries):
        try:
            return Connection(server)
        except Exception as e:
            print(f'  连接 {server} 失败（{i+1}/{retries}）: {e}；{wait}s 后重试', flush=True)
            time.sleep(wait)
    return None


def read_trace(conn, tree, sig, shot, max_pts=200000, verbose=False):
    try:
        conn.openTree(tree, shot)
        t = np.asarray(conn.get(f'dim_of({sig})').data(), dtype=np.float64).flatten()
        y = np.asarray(conn.get(f'data({sig})').data(), dtype=np.float64).flatten()
        conn.closeTree(tree, shot)
        ok = np.isfinite(t) & np.isfinite(y) & (len(t) == len(y))
        if not ok.any():
            return None
        return t[ok], y[ok]
    except Exception as e:
        if verbose:
            print(f'      [read_trace {tree} {shot}] {type(e).__name__}: {e}', flush=True)
        try:
            conn.closeTree(tree, shot)
        except Exception:
            pass
        return None


def read_times(conn, tree, sig, shot, verbose=False):
    """只读时间基（TS 采样时刻用；TS_EAST 的 data() 与 dim_of 维度不匹配）。"""
    try:
        conn.openTree(tree, shot)
        t = np.asarray(conn.get(f'dim_of({sig})').data(), dtype=np.float64).flatten()
        conn.closeTree(tree, shot)
        t = t[np.isfinite(t)]
        return t[(t > 0.5) & (t < 1000)]
    except Exception as e:
        if verbose:
            print(f'      [read_times {tree} {shot}] {type(e).__name__}: {e}', flush=True)
        try:
            conn.closeTree(tree, shot)
        except Exception:
            pass
        return None


def main():
    parser = argparse.ArgumentParser(description='筛选含 L-H 转换的留出炮')
    parser.add_argument('--shot-start', type=int, default=150000)
    parser.add_argument('--shot-end', type=int, default=160000)
    parser.add_argument('--max-shots', type=int, default=15)
    parser.add_argument('--h-side-min', type=int, default=2,
                        help='阈值每侧最少 TS 时刻数')
    parser.add_argument('--debug', action='store_true',
                        help='统计并打印各失败环节的数量分布')
    parser.add_argument('--ts-scan', action='store_true',
                        help='仅普查区间内哪些炮 TS_EAST 可读（不筛选混合模式）')
    args = parser.parse_args()

    if not HAS_MDS:
        print('错误: MDSplus 不可用')
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)
    print('连接 202.127.204.42（energy_east）...', flush=True)
    conn42 = connect_retry('202.127.204.42')
    print('连接 202.127.204.12（EAST）...', flush=True)
    conn12 = connect_retry('202.127.204.12')
    if conn42 is None or conn12 is None:
        print('连接失败，退出', flush=True)
        sys.exit(1)

    if args.ts_scan:
        # TS 普查：列出区间内 TS_EAST 可读且点数 >=4 的炮
        have_ts = []
        for i, shot in enumerate(range(args.shot_start, args.shot_end + 1)):
            tt = read_times(conn42, 'TS_EAST', r'\Te_coreTS', shot,
                            verbose=(i < 5))
            if tt is not None and len(tt) >= 4:
                have_ts.append((shot, len(tt)))
        print(f'\nTS 普查：{args.shot_start}-{args.shot_end} 内 TS_EAST 可读的炮 '
              f'共 {len(have_ts)} 个：', flush=True)
        for s, n in have_ts:
            print(f'  {s}（{n} 点）', flush=True)
        return

    found = []
    n_tried = 0
    debug_counts = {'no_h98_tree': 0, 'h98_short': 0, 'no_ts_tree': 0,
                    'ts_short': 0, 'no_cross': 0, 'no_sxr': 0}
    for shot in range(args.shot_start, args.shot_end + 1):
        if shot in EXCLUDE:
            continue
        n_tried += 1
        # 1) H98 迹
        tr = read_trace(conn42, 'energy_east', r'\H98_MHD', shot)
        if tr is None:
            debug_counts['no_h98_tree'] += 1
            if args.debug and n_tried <= 40:
                print(f'  [{shot}] energy_east 不可读', flush=True)
            continue
        if len(tr[0]) < 20:
            debug_counts['h98_short'] += 1
            if args.debug and n_tried <= 40:
                print(f'  [{shot}] H98 仅 {len(tr[0])} 点', flush=True)
            continue
        th, h98 = tr
        # 2) TS 采样时刻（只读时间基）
        tts = read_times(conn42, 'TS_EAST', r'\Te_coreTS', shot)
        if tts is None:
            debug_counts['no_ts_tree'] += 1
            if args.debug and n_tried <= 40:
                print(f'  [{shot}] H98 有 {len(th)} 点但 TS_EAST 不可读', flush=True)
            continue
        if len(tts) < 4:
            debug_counts['ts_short'] += 1
            if args.debug and n_tried <= 40:
                print(f'  [{shot}] TS 仅 {len(tts)} 点', flush=True)
            continue
        # 3) 阈值两侧 TS 时刻
        h_at_ts = np.interp(tts, th, h98)
        lo = tts[h_at_ts < 0.7]
        hi = tts[h_at_ts >= 0.7]
        if len(lo) < args.h_side_min or len(hi) < args.h_side_min:
            debug_counts['no_cross'] += 1
            if args.debug and n_tried <= 40:
                print(f'  [{shot}] 有 TS {len(tts)} 点但不跨 0.7（L {len(lo)}/H {len(hi)}，'
                      f'H98[{h98.min():.2f},{h98.max():.2f}]）', flush=True)
            continue
        # 4) SXR10D 迹（顺带落盘）
        sxr = read_trace(conn12, 'EAST', r'\SXR10D', shot)
        if sxr is None:
            sxr = read_trace(conn12, 'east_1', r'\SXR10D', shot)
        if sxr is None:
            debug_counts['no_sxr'] += 1
            print(f'{shot}: H98 跨 0.7（L {len(lo)} / H {len(hi)} 个 TS 时刻）但 SXR10D 不可读，跳过',
                  flush=True)
            continue
        np.savez(os.path.join(OUT_DIR, f'shot{shot}_EAST_SXR10D.npz'),
                 time=sxr[0], signal=sxr[1])
        np.savez(os.path.join(OUT_DIR, f'shot{shot}_energy_east_H98_MHD.npz'),
                 time=th, signal=h98)
        # 每侧各取至多 4 个时刻（靠近转换的两侧优先）
        lo_sel = sorted(lo, reverse=True)[:4]
        hi_sel = sorted(hi)[:4]
        found.append({'shot': shot,
                      'H98_min': float(h98.min()), 'H98_max': float(h98.max()),
                      'ts_lo': [round(float(t), 3) for t in lo_sel],
                      'ts_hi': [round(float(t), 3) for t in hi_sel]})
        print(f'{shot}: 入选（H98[{h98.min():.2f},{h98.max():.2f}]，'
              f'L 侧 {len(lo)} / H 侧 {len(hi)} 个 TS 时刻）', flush=True)
        if len(found) >= args.max_shots:
            break

    os.makedirs(os.path.dirname(SHORTLIST), exist_ok=True)
    with open(SHORTLIST, 'w') as f:
        json.dump({'shots_found': len(found), 'shots': found}, f, indent=2)
    print(f'\n完成：扫描 {n_tried} 炮，入选 {len(found)} 炮 → {SHORTLIST}',
          flush=True)
    print(f'SXR/H98 npz → {OUT_DIR}', flush=True)
    if args.debug:
        print('失败环节统计:', debug_counts, flush=True)


if __name__ == '__main__':
    main()
