# -*- coding: utf-8 -*-
"""
probe_mode_signals.py v3 — 定向抓取 L-H 判别候选信号（2026-12-22）

v2 教训：嵌套节点（\TOP.X:NAME）只取末段名抓迹必失败。v3 从 node_dumps
清单还原完整 TDI 路径（\\TOP.X:NAME），按显式候选清单抓迹。

候选（本地枚举已确认存在）：
  EAST(204.12):  SXR10U/SXR10D/SXR11U/SXR11D（软X射线多弦）、
                 CIIIL1/CIIIU1/CIIIL2（CIII 边界杂质辐射）、
                 CECE01/CECE02（ECE 温度）、BOLO1/BOLO2（辐射热计）
  analysis(204.42): PRADTOT_AXUV、PRADTOT_BOLO、R_AXUV、R_BOLO（辐射功率）
  energy_east(204.42): H98_MHD（参照）、H98_DIA、H89_DIA、TAUE_MHD、TAUE_DIA、
                 BETAP、ENG（储能/约束量，与 H98 同源，作一致性检查）

每个命中信号与 H98_MHD 迹一并存 npz，取回本地判断 L-H 过渡一致性。

用法（服务器）:
  export PYTHONPATH=/usr/local/mdsplus/python
  python3 paper/probe_mode_signals.py --shot 156005 156100 156400 156900
"""

import os
import sys
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

try:
    from MDSplus.connection import Connection
    HAS_MDS = True
except ImportError:
    HAS_MDS = False

# 显式候选：tree -> 优先名列表（按序取第一个可读者）
CANDIDATES = {
    '202.127.204.12': {
        'EAST': ['SXR10U', 'SXR10D', 'SXR11U', 'SXR11D', 'SXR10F', 'SXR12U',
                 'CIIIL1', 'CIIIU1', 'CIIIL2', 'CIIIL3', 'CIIIM1',
                 'CECE01', 'CECE02', 'CECE03', 'BOLO1', 'BOLO2', 'BOLO3'],
    },
    '202.127.204.42': {
        'analysis': ['PRADTOT_AXUV', 'PRADTOT_BOLO', 'PRAD_AXUV', 'PRAD_BOLO',
                     'R_AXUV', 'R_BOLO'],
        'energy_east': ['H98_MHD', 'H98_DIA', 'H89_DIA', 'H89_MHD',
                        'TAUE_MHD', 'TAUE_DIA', 'TAUE', 'BETAP', 'ENG'],
    },
}


def find_fullpath(dump_file, name):
    """从节点清单还原该名字的完整路径（如 \EAST::TOP.A:SXR10U）。"""
    if not os.path.exists(dump_file):
        return None
    with open(dump_file, 'r') as f:
        for line in f:
            s = line.strip().strip("b'").strip()
            if s.endswith(':' + name) or s.endswith(':' + name):
                return s
    return None


def fullpath_to_tdi(full):
    """\TREE::TOP.A:NAME -> \\TOP.A:NAME（strip 树前缀）。"""
    part = full.split('::', 1)[1] if '::' in full else full.lstrip('\\')
    return '\\' + part


def fetch_trace(conn, tree, sig, shot, max_pts=200000):
    try:
        conn.openTree(tree, shot)
        dim = conn.get(f'dim_of({sig})').data()
        t = np.asarray(dim, dtype=np.float64)
        y = np.asarray(conn.get(f'data({sig})').data(), dtype=np.float64)
        conn.closeTree(tree, shot)
        if t.ndim != 1 or len(t) < 10 or len(y) != len(t):
            return None
        ok = np.isfinite(t) & np.isfinite(y)
        t, y = t[ok], y[ok]
        if len(t) > max_pts:
            idx = np.linspace(0, len(t) - 1, max_pts).astype(int)
            t, y = t[idx], y[idx]
        return t, y
    except Exception as e:
        try:
            conn.closeTree(tree, shot)
        except Exception:
            pass
        return None


def main():
    parser = argparse.ArgumentParser(description='定向抓取 L-H 判别候选信号 v3')
    parser.add_argument('--shot', type=int, nargs='+', default=[156005, 156100, 156400, 156900])
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    if not HAS_MDS:
        print('错误: MDSplus 不可用')
        sys.exit(1)

    out_dir = args.out or os.path.join(SCRIPT_DIR, 'paper_results', 'mode_signal_probe')
    dump_dir = os.path.join(out_dir, 'node_dumps')
    os.makedirs(out_dir, exist_ok=True)

    for shot in args.shot:
        print(f"\n{'='*64}\nshot {shot}\n{'='*64}")
        for server, trees in CANDIDATES.items():
            try:
                conn = Connection(server)
            except Exception as e:
                print(f"[{server}] 无法连接: {e}")
                continue
            for tree, names in trees.items():
                dump_file = os.path.join(
                    dump_dir, f'{server.replace(".", "_")}_{tree}_{shot}.txt')
                print(f"\n--- {server} :: {tree} ---")
                n_ok = 0
                for name in names:
                    full = find_fullpath(dump_file, name)
                    if full is None:
                        print(f"   ✗ {name:16s} [清单中未找到]")
                        continue
                    sig = fullpath_to_tdi(full)
                    tr = fetch_trace(conn, tree, sig, shot)
                    if tr is None:
                        print(f"   ✗ {name:16s} [不可读: {sig}]")
                        continue
                    t, y = tr
                    # 附 H98 参照
                    h98_t = h98_y = None
                    try:
                        c2 = Connection('202.127.204.42')
                        c2.openTree('energy_east', shot)
                        h98_t = np.asarray(c2.get(r'dim_of(\H98_MHD)').data(), dtype=np.float64)
                        h98_y = np.asarray(c2.get(r'data(\H98_MHD)').data(), dtype=np.float64)
                        c2.closeTree('energy_east', shot)
                        c2.disconnect()
                    except Exception:
                        pass
                    fname = f'shot{shot}_{tree}_{name}.npz'
                    np.savez(os.path.join(out_dir, fname),
                             time=t, signal=y, tree=tree, node=name, tdi_path=sig,
                             h98_time=h98_t, h98=h98_y)
                    n_ok += 1
                    print(f"   ✓ {name:16s} n={len(t):7d} [{y.min():.4g},{y.max():.4g}] → {fname}")
                print(f"   （{tree}: {n_ok}/{len(names)} 可读）")
            try:
                conn.disconnect()
            except Exception:
                pass

    print(f"\n完成。npz: {out_dir}")


if __name__ == '__main__':
    main()
