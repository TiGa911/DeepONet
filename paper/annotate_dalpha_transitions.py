# -*- coding: utf-8 -*-
"""
annotate_dalpha_transitions.py — 标注 Dα 迹中的 L→H / H→L 转换时刻

算法：中值滤波 → 滚动基线 → 检测持续突降（L→H 候选）与持续回升（H→L 候选）
的**沿时刻**（不依赖幅度——锂化壁处理会抑制 Dα 绝对幅度）。

输出：
  {shot}_transitions.json  — [{"t": 3.123, "type": "LH"}, ...]
  {shot}_dalpha_annot.png   — 人工复核图（转换候选 + H98 迹对照）

用法（服务器）:
  python3 paper/annotate_dalpha_transitions.py --dalpha-dir ./paper/paper_results/dalpha \
      --output ./paper/paper_results/dalpha
人工复核 PNG 后，可编辑 JSON 修正标注，再运行评估脚本。
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)


def detect_transitions(t, y, drop_frac=0.35, rise_frac=0.5,
                       min_duration=0.02, filter_win=0.01, baseline_win=0.2):
    """检测 L→H（持续突降）与 H→L（持续回升）转换候选。

    Args:
        t, y: Dα 时间迹（升序）
        drop_frac: 相对滚动基线的降幅阈值（LH 候选）
        rise_frac: 相对滚动基线的升幅阈值（HL 候选）
        min_duration: 候选沿最短持续时间（秒）
        filter_win: 中值滤波窗口（秒）
        baseline_win: 滚动基线窗口（秒）
    Returns:
        events: [{'t': ..., 'type': 'LH'|'HL'}, ...]，按时间排序
    """
    order = np.argsort(t)
    t = np.asarray(t, dtype=np.float64)[order]
    y = np.asarray(y, dtype=np.float64)[order]

    dt = float(np.median(np.diff(t))) if t.size > 1 else 1e-3
    fw = max(int(filter_win / dt), 1)
    bw = max(int(baseline_win / dt), 3)

    # 中值滤波
    yf = y.copy()
    if fw > 1:
        k = fw // 2
        yf = np.convolve(yf, np.ones(fw) / fw, mode='same')
        if k > 0:
            yf[:k] = yf[k]
            yf[-k:] = yf[-k - 1]

    # 滚动基线 = 过去 bw 点的中位数（滞后基线，适合检测突降/回升）
    base = np.full_like(yf, np.nan)
    for i in range(bw, len(yf)):
        base[i] = np.median(yf[i - bw:i])
    # 尾部用已有基线
    base[:bw] = np.nanmedian(yf[:bw])

    rel = (yf - base) / np.maximum(np.abs(base), 1e-12)

    # 状态机：找持续低于 -drop_frac 的段（LH）与高于 rise_frac 的段（HL）
    events = []
    state = None      # 'LH' / 'HL' / None
    seg_start = None

    for i in range(len(yf)):
        if rel[i] < -drop_frac:
            s = 'LH'
        elif rel[i] > rise_frac:
            s = 'HL'
        else:
            s = None

        if s != state:
            if state is not None and seg_start is not None:
                dur = t[i - 1] - t[seg_start]
                if dur >= min_duration:
                    # 转换时刻取该段起点（突降沿/回升沿的起始）
                    events.append({'t': float(t[seg_start]), 'type': state,
                                   'duration': float(dur)})
            state = s
            seg_start = i

    if state is not None and seg_start is not None:
        dur = t[-1] - t[seg_start]
        if dur >= min_duration:
            events.append({'t': float(t[seg_start]), 'type': state,
                           'duration': float(dur)})

    # 合并相邻同类型事件（间隔 < 50 ms）
    merged = []
    for ev in sorted(events, key=lambda e: e['t']):
        if merged and ev['type'] == merged[-1]['type'] \
                and ev['t'] - merged[-1]['t'] < 0.05:
            merged[-1]['duration'] += ev['duration']
        else:
            merged.append(ev)
    return merged


def plot_annotations(shot, t, y, events, h98_t, h98_y, out_png):
    """生成人工复核图：Dα 迹 + 转换候选标记 + H98 迹对照。"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1]})
    ax = axes[0]
    ax.plot(t, y, color='#333333', lw=0.8, label='Dα')
    for ev in events:
        color = '#c0392b' if ev['type'] == 'LH' else '#2471a3'
        ax.axvline(ev['t'], color=color, ls='--', lw=1.2)
        ax.text(ev['t'], ax.get_ylim()[1] * 0.95, ev['type'],
                color=color, fontsize=9, ha='center', va='top')
    ax.set_ylabel('Dα (a.u.)')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title(f'shot {shot} — Dα transitions (candidates)')

    ax2 = axes[1]
    if h98_t is not None and len(h98_t) > 0:
        ax2.plot(h98_t, h98_y, color='#148f77', lw=1.2, label='H98')
        ax2.axhline(0.7, color='gray', ls=':', lw=0.8)
        for ev in events:
            color = '#c0392b' if ev['type'] == 'LH' else '#2471a3'
            ax2.axvline(ev['t'], color=color, ls='--', lw=1.2)
    ax2.set_ylabel('H98')
    ax2.set_xlabel('time (s)')
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  复核图已保存: {out_png}")


def main():
    parser = argparse.ArgumentParser(description='标注 Dα 转换时刻')
    parser.add_argument('--dalpha-dir', type=str, required=True,
                        help='fetch_dalpha.py 的输出目录（含 {shot}_dalpha.npz）')
    parser.add_argument('--drop-frac', type=float, default=0.35,
                        help='LH 突降阈值（相对滚动基线）')
    parser.add_argument('--rise-frac', type=float, default=0.5,
                        help='HL 回升阈值（相对滚动基线）')
    parser.add_argument('--min-duration', type=float, default=0.02,
                        help='最短沿持续时间（秒）')
    parser.add_argument('--filter-win', type=float, default=0.01,
                        help='中值滤波窗口（秒）')
    parser.add_argument('--baseline-win', type=float, default=0.2,
                        help='滚动基线窗口（秒）')
    args = parser.parse_args()

    dalpha_dir = Path(args.dalpha_dir)
    npz_files = sorted(dalpha_dir.glob('*_dalpha.npz'))
    if not npz_files:
        print("未找到 *_dalpha.npz，请先运行 fetch_dalpha.py。")
        sys.exit(1)

    for npz_path in npz_files:
        shot = int(npz_path.name.split('_')[0])
        print(f"\n=== shot {shot} ===")
        data = np.load(npz_path)
        t = np.asarray(data['t'], dtype=np.float64)
        y = np.asarray(data['signal'], dtype=np.float64)
        h98_t = np.asarray(data.get('h98_t', np.array([])), dtype=np.float64)
        h98_y = np.asarray(data.get('h98', np.array([])), dtype=np.float64)

        events = detect_transitions(
            t, y, drop_frac=args.drop_frac, rise_frac=args.rise_frac,
            min_duration=args.min_duration, filter_win=args.filter_win,
            baseline_win=args.baseline_win)
        for ev in events:
            print(f"  {ev['type']} @ {ev['t']:.3f}s (dur={ev['duration']*1e3:.0f}ms)")

        out_json = dalpha_dir / f'{shot}_transitions.json'
        with open(out_json, 'w') as f:
            json.dump([{'t': ev['t'], 'type': ev['type']} for ev in events],
                      f, indent=2, ensure_ascii=False)
        print(f"  转换标注已保存: {out_json}")

        plot_annotations(shot, t, y, events,
                         h98_t if len(h98_t) else None,
                         h98_y if len(h98_y) else None,
                         dalpha_dir / f'{shot}_dalpha_annot.png')

    print("\n请人工复核各 PNG；如需修正，直接编辑 {shot}_transitions.json。")


if __name__ == '__main__':
    main()
