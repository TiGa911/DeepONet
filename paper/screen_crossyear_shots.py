# -*- coding: utf-8 -*-
"""
screen_crossyear_shots.py — 筛选 2018-2021 老实验季留出炮（跨年份泛化评估，2026-12-29）

目的：导师建议①路线 B——为"跨实验季泛化"补充评估寻找训练语料之外的老炮。
判据（按优先级）：
  1) 不在训练 160 炮、主测试 7 炮、补充 15 炮、LHW 12 炮之列；
  2) energy_east\\H98_MHD 可读（>=20 点）；
  3) TS_EAST\\Te_coreTS 时间基 >=3 个有效采样时刻（0.5 < t < 1000）；
  4) efit_east 树存在（gfile 可用，剖面生成管线需要）；
  5) 优先选 H98 跨 0.7 的混合炮（两侧各 >=2 个 TS 时刻），不足时补充
     单侧炮（全 H 或全 L，取平顶段时刻）。
  6) 入选炮顺带抓取 EAST\\SXR10D 与 H98 迹落盘，供取回。

输出：paper_results/_crossyear_shortlist.json + paper_results/crossyear_probe/*.npz

用法（服务器）:
  export PYTHONPATH=/usr/local/mdsplus/python
  python3 paper/screen_crossyear_shots.py --shot-start 66000 --shot-end 82000 --max-shots 8
  python3 paper/screen_crossyear_shots.py --shot-start 66000 --shot-end 82000 --ts-scan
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

# 训练集 160 炮（本地 profile_nn_data 全量清单，2026-12-29 生成）
TRAIN_SHOTS = {
    60150, 62200, 62275, 62500, 62575, 62650, 62850, 62944, 62950, 63425,
    63486, 63487, 63488, 63496, 63500, 63501, 63504, 63505, 63510, 63514,
    63515, 63516, 63517, 63518, 63519, 63520, 63524, 63525, 63548, 63575,
    63625, 63650, 63800, 66675, 67425, 69100, 70100, 70900, 73100, 75150,
    81481, 124092, 124100, 124102, 124104, 124105, 124107, 128200, 137800,
    137809, 137817, 137937, 137951, 138050, 138450, 138900, 138950, 139850,
    140087, 140088, 140089, 140090, 140091, 140092, 140093, 140094, 140095,
    140096, 140277, 140278, 140280, 140281, 140282, 140283, 140285, 140287,
    140288, 140289, 140290, 140291, 140292, 140293, 140295, 140296, 140299,
    140300, 140301, 140302, 140303, 140305, 140661, 140664, 140665, 140671,
    140672, 140673, 140675, 140676, 140677, 140678, 140679, 140680, 140681,
    140682, 140683, 140684, 140687, 140691, 140692, 140693, 140694, 140695,
    140696, 140699, 140707, 140709, 140711, 140712, 140713, 140714, 140715,
    140716, 140717, 140718, 140720, 140722, 140723, 140724, 140727, 140728,
    140733, 140734, 140737, 140738, 140739, 143600, 143618, 143620, 143624,
    143628, 143634, 145000, 145100, 145200, 145400, 145500, 145600, 145800,
    146000, 146200, 146500, 146700, 146900, 148000, 148100, 148600, 149000,
    149400, 149500, 149600,
}
TEST7 = {156005, 156010, 156100, 156400, 156900, 158100, 158500}
EXT15 = {150086, 150087, 150088, 150618, 150620, 150648, 150664,
         150686, 150763, 150776, 150778, 150789, 150872, 150886, 150921}
LHW12 = {156017, 156021, 156083, 156126, 156127, 156128, 156129,
         156348, 156350, 156351, 156352, 156353}
EXCLUDE = TRAIN_SHOTS | TEST7 | EXT15 | LHW12

OUT_DIR = os.path.join(SCRIPT_DIR, 'paper_results', 'crossyear_probe')
SHORTLIST = os.path.join(SCRIPT_DIR, 'paper_results', '_crossyear_shortlist.json')


def approx_year(shot):
    if 66000 <= shot <= 68999:
        return 2018
    if 69000 <= shot <= 71999:
        return 2019
    if 72000 <= shot <= 75999:
        return 2020
    if 80000 <= shot <= 82999:
        return 2021
    return 0


def connect_retry(server, retries=5, wait=10):
    for i in range(retries):
        try:
            return Connection(server)
        except Exception as e:
            print(f'  连接 {server} 失败（{i+1}/{retries}）: {e}；{wait}s 后重试', flush=True)
            time.sleep(wait)
    return None


def read_trace(conn, tree, sig, shot, verbose=False):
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


def has_gfile(conn42, conn12, shot):
    """efit_east 树是否存在（gfile 可读性检查）。"""
    for conn in (conn42, conn12):
        try:
            conn.openTree('efit_east', shot)
            conn.closeTree('efit_east', shot)
            return True
        except Exception:
            try:
                conn.closeTree('efit_east', shot)
            except Exception:
                pass
    return False


def main():
    parser = argparse.ArgumentParser(description='筛选 2018-2021 跨年份留出炮')
    parser.add_argument('--shot-start', type=int, default=66000)
    parser.add_argument('--shot-end', type=int, default=82000)
    parser.add_argument('--max-shots', type=int, default=8)
    parser.add_argument('--h-side-min', type=int, default=2,
                        help='阈值每侧最少 TS 时刻数（跨 0.7 判据）')
    parser.add_argument('--debug', action='store_true',
                        help='统计并打印各失败环节的数量分布')
    parser.add_argument('--ts-scan', action='store_true',
                        help='仅普查区间内哪些炮 TS_EAST 可读（不筛选）')
    args = parser.parse_args()

    if not HAS_MDS:
        print('错误: MDSplus 不可用')
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)
    print('连接 202.127.204.42（energy_east/TS/efit）...', flush=True)
    conn42 = connect_retry('202.127.204.42')
    print('连接 202.127.204.12（EAST）...', flush=True)
    conn12 = connect_retry('202.127.204.12')
    if conn42 is None or conn12 is None:
        print('连接失败，退出', flush=True)
        sys.exit(1)

    if args.ts_scan:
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

    candidates = []
    n_tried = 0
    debug_counts = {'no_h98_tree': 0, 'h98_short': 0, 'no_ts_tree': 0,
                    'ts_short': 0, 'no_gfile': 0}
    for shot in range(args.shot_start, args.shot_end + 1):
        if shot in EXCLUDE:
            continue
        n_tried += 1
        tr = read_trace(conn42, 'energy_east', r'\H98_MHD', shot)
        if tr is None:
            debug_counts['no_h98_tree'] += 1
            continue
        if len(tr[0]) < 20:
            debug_counts['h98_short'] += 1
            continue
        th, h98 = tr
        tts = read_times(conn42, 'TS_EAST', r'\Te_coreTS', shot)
        if tts is None:
            debug_counts['no_ts_tree'] += 1
            continue
        if len(tts) < 3:
            debug_counts['ts_short'] += 1
            continue
        if not has_gfile(conn42, conn12, shot):
            debug_counts['no_gfile'] += 1
            continue
        h_at_ts = np.interp(tts, th, h98)
        lo = tts[h_at_ts < 0.7]
        hi = tts[h_at_ts >= 0.7]
        crossing = len(lo) >= args.h_side_min and len(hi) >= args.h_side_min
        candidates.append({'shot': shot,
                           'year': approx_year(shot),
                           'crossing': crossing,
                           'n_lo': int(len(lo)), 'n_hi': int(len(hi)),
                           'H98_min': float(h98.min()), 'H98_max': float(h98.max()),
                           'ts_all': sorted(round(float(t), 3) for t in tts)})
        if args.debug:
            print(f'  [{shot}] 候选（跨 0.7={crossing}，L {len(lo)}/H {len(hi)} 个 TS 时刻，'
                  f'H98[{h98.min():.2f},{h98.max():.2f}]）', flush=True)

    # 排序：混合炮优先，其次按 H98 动态范围
    candidates.sort(key=lambda c: (-int(c['crossing']),
                                   -(c['H98_max'] - c['H98_min'])))
    selected = candidates[:args.max_shots]
    print(f'\n扫描 {n_tried} 炮，候选 {len(candidates)} 炮，入选 {len(selected)} 炮',
          flush=True)

    # 入选炮抓取 SXR10D + H98 落盘
    found = []
    for c in selected:
        shot = c['shot']
        sxr = read_trace(conn12, 'EAST', r'\SXR10D', shot)
        if sxr is None:
            sxr = read_trace(conn12, 'east_1', r'\SXR10D', shot)
        if sxr is not None:
            np.savez(os.path.join(OUT_DIR, f'shot{shot}_EAST_SXR10D.npz'),
                     time=sxr[0], signal=sxr[1])
        tr = read_trace(conn42, 'energy_east', r'\H98_MHD', shot)
        if tr is not None:
            np.savez(os.path.join(OUT_DIR, f'shot{shot}_energy_east_H98_MHD.npz'),
                     time=tr[0], signal=tr[1])
        # 时刻选择：混合炮取两侧各至多 3 个；单侧炮取平顶段至多 6 个（均匀间隔）
        entry = {'shot': shot, 'year': c['year'],
                 'H98_min': c['H98_min'], 'H98_max': c['H98_max'],
                 'crossing': c['crossing']}
        if c['crossing']:
            th, h98 = read_trace(conn42, 'energy_east', r'\H98_MHD', shot)
            tts = np.array(c['ts_all'])
            h_at_ts = np.interp(tts, th, h98)
            lo = tts[h_at_ts < 0.7]
            hi = tts[h_at_ts >= 0.7]
            entry['ts_lo'] = [round(float(t), 3) for t in sorted(lo, reverse=True)[:3]]
            entry['ts_hi'] = [round(float(t), 3) for t in sorted(hi)[:3]]
        else:
            ts_all = np.array(c['ts_all'])
            if len(ts_all) <= 6:
                picks = ts_all
            else:
                idx = np.linspace(0, len(ts_all) - 1, 6).astype(int)
                picks = ts_all[idx]
            entry['ts_any'] = [round(float(t), 3) for t in picks]
        found.append(entry)
        print(f"  {shot}（约 {c['year']} 年，跨 0.7={c['crossing']}）："
              f"入选", flush=True)

    with open(SHORTLIST, 'w') as f:
        json.dump({'shots_found': len(found), 'shots': found}, f, indent=2)
    print(f'\n完成 → {SHORTLIST}', flush=True)
    print(f'SXR/H98 npz → {OUT_DIR}', flush=True)
    if args.debug:
        print('失败环节统计:', debug_counts, flush=True)


if __name__ == '__main__':
    main()
