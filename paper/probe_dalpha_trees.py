# -*- coding: utf-8 -*-
r"""
probe_dalpha_trees.py — 诊断 EAST MDSplus 中 Dα 信号的实际位置

fetch_dalpha.py 的候选全部失败时运行本脚本诊断：
  1. 每台服务器的 sanity check（204.12: EAST 树 \PLHI2；204.42: energy_east 树 \H98_MHD）
  2. 各服务器上候选树能否打开、候选信号是否命中
  3. 可选 --list-nodes 列出顶层节点名（人工发现 Dα 相关节点）

用法（服务器，需先 export PYTHONPATH=/usr/local/mdsplus/python）:
  python3 paper/probe_dalpha_trees.py --shot 156100
  python3 paper/probe_dalpha_trees.py --shot 156100 --list-nodes
"""

import os
import sys
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

try:
    import MDSplus
    from MDSplus.connection import Connection
    HAS_MDS = True
except ImportError:
    HAS_MDS = False

# 服务器 -> 候选树名（EAST 主机信号在 204.12，诊断信号在 204.42）
SERVER_TREES = {
    '202.127.204.12': ['EAST', 'east_1'],
    '202.127.204.42': ['analysis', 'EM_EAST', 'VIS_EAST', 'PD_EAST', 'PDD_EAST'],
}

# 精确通配查询模式（TDI getnci 支持 \TOP.*** 多级通配 + 末级名字通配）
PATTERNS = [
    r'\TOP.***:DALPHA*',
    r'\TOP.***:DALPHA_*',
    r'\TOP.***:DA*',
    r'\TOP.***:DAS*',
    r'\TOP.***:*DALPHA*',
    r'\TOP.***:HALPHA*',
    r'\TOP.***:D_A*',
]


def probe_read(conn, signal):
    """测试某信号节点是否可读（有 dim_of 与 data）。"""
    try:
        dim = conn.get(f'dim_of({signal})').data()
        _ = conn.get(f'data({signal})').data()
        return dim is not None and len(np.atleast_1d(dim)) > 10
    except Exception:
        return False


# 逐点读取测试的候选信号（在能打开的树里依次试）
SIGNALS = [
    r'\Dalpha', r'\dalpha', r'\Da1', r'\DA1', r'\DA', r'\Da', r'\da',
    r'\D_alpha', r'\DALPHA', r'\Halpha', r'\HA', r'\H_alpha',
    r'\Dalpha_lower', r'\Dalpha_upper', r'\Dalpha_divertor', r'\Da_ha',
]


def sanity_check(conn, server, shot):
    """各服务器的连通性 sanity check。"""
    try:
        if server == '202.127.204.12':
            conn.openTree('EAST', shot)
            t = conn.get(r'dim_of(\PLHI2)').data()
            conn.closeTree('EAST', shot)
            print(f"  [{server}] sanity OK: EAST\\PLHI2 迹长 {len(t)}")
            return True
        else:
            conn.openTree('energy_east', shot)
            t = conn.get(r'dim_of(\H98_MHD)').data()
            conn.closeTree('energy_east', shot)
            print(f"  [{server}] sanity OK: energy_east\\H98_MHD 迹长 {len(t)}")
            return True
    except Exception as e:
        print(f"  [{server}] sanity FAIL: {type(e).__name__} — {e}")
        return False


def list_tree_nodes(conn, tree, shot, pattern_hint=None, max_depth=3):
    """经 mdsip 枚举树节点：先试 TDI 通配，失败则递归枚举子节点。

    通配表达式注意 TDI 转义：getnci("\\\\TOP.***","FULLPATH")（TDI 收到 \\TOP.***）。

    Args:
        conn: 已连接的 MDSplus Connection
        tree: 树名
        shot: 炮号
        pattern_hint: 只返回名字含这些子串的节点（如 ['da', 'alpha', 'ha']）
        max_depth: 递归枚举的最大深度
    Returns:
        (total_count, matched_names) 或 None（失败）
    """
    names = None
    try:
        conn.openTree(tree, shot)
        # 尝试 1：TDI 通配全树枚举
        for expr in [r'getnci("\\TOP.***", "FULLPATH")',
                     r'getnci("***", "FULLPATH")']:
            try:
                data = conn.get(expr).data()
                names = [str(n) for n in np.atleast_1d(data)]
                break
            except Exception:
                continue
        if names is None:
            # 尝试 2：从 \TOP 开始逐层枚举子节点（深度受限）
            names = _walk_children(conn, r'\TOP', depth=0, max_depth=max_depth)
        conn.closeTree(tree, shot)
    except Exception as e:
        try:
            conn.closeTree(tree, shot)
        except Exception:
            pass
        print(f"      （列节点失败: {type(e).__name__} — {e}）")
        return None

    if pattern_hint is None:
        return len(names), names
    matched = [n for n in names if any(p in n.lower() for p in pattern_hint)]
    return len(names), matched


def _walk_children(conn, path, depth, max_depth, limit=20000):
    """递归枚举 path 下的子节点全路径（经 getnci CHILDREN_NIDS）。

    注意：path 嵌入 TDI 字符串时需把反斜杠转义为双反斜杠。
    """
    out = [path]
    if depth >= max_depth:
        return out
    esc = path.replace('\\', '\\\\')
    try:
        nids = conn.get(f'getnci("{esc}", "CHILDREN_NIDS")').data()
    except Exception:
        return out
    for nid in np.atleast_1d(nids):
        if len(out) > limit:
            break
        try:
            name = str(conn.get(f'getnci({int(nid)}, "NODE_NAME")').data())
            full = f'{path}.{name}'
        except Exception:
            continue
        out.extend(_walk_children(conn, full, depth + 1, max_depth))
    return out


def main():
    parser = argparse.ArgumentParser(description='诊断 Dα 信号位置')
    parser.add_argument('--shot', type=int, nargs='+', default=[156100])
    parser.add_argument('--list-nodes', action='store_true',
                        help='列出顶层节点名（可能很多，默认关闭）')
    parser.add_argument('--dump', type=str, default=None,
                        help='把全量节点路径 dump 到指定文本文件（取回本地 grep 分析）')
    args = parser.parse_args()

    if not HAS_MDS:
        print("错误: MDSplus 不可用")
        sys.exit(1)

    for shot in args.shot:
        print(f"\n{'='*60}\nshot {shot}\n{'='*60}")
        for server, trees in SERVER_TREES.items():
            print(f"\n--- 服务器 {server} ---")
            try:
                conn = Connection(server)
            except Exception as e:
                print(f"  无法连接: {e}")
                continue
            sanity_check(conn, server, shot)

            for tree in trees:
                try:
                    conn.openTree(tree, shot)
                except Exception as e:
                    print(f"  {tree}: 无法打开 ({type(e).__name__})")
                    continue

                hits = []
                for sig in SIGNALS:
                    try:
                        dim = conn.get(f'dim_of({sig})').data()
                        hits.append((sig, len(dim) if dim is not None else '?'))
                    except Exception:
                        pass
                try:
                    conn.closeTree(tree, shot)
                except Exception:
                    pass

                if hits:
                    print(f"  {tree}: 打开成功，命中信号:")
                    for sig, n in hits:
                        print(f"      {sig}  (n={n})")
                else:
                    print(f"  {tree}: 打开成功，但 {len(SIGNALS)} 个候选信号均无命中")

                if args.dump:
                    # 全量 dump：把该树所有节点全路径写入文本文件
                    res = list_tree_nodes(conn, tree, shot, pattern_hint=None)
                    if res is not None:
                        total, names = res
                        dump_path = f'{args.dump}.{tree}.{shot}.txt'
                        with open(dump_path, 'w') as f:
                            f.write('\n'.join(names))
                        print(f"  {tree}: 已 dump {total} 个节点 → {dump_path}")

                if args.list_nodes:
                    # 精确通配查询（服务器端过滤，不截断）：
                    # 先按 DALPHA/DA* 等模式搜，再对命中节点逐一验证可读性
                    print(f"  {tree}: 精确通配查询:")
                    any_hit = False
                    for pat in PATTERNS:
                        esc = pat.replace('\\', '\\\\')
                        try:
                            data = conn.get(f'getnci("{esc}", "FULLPATH")').data()
                        except Exception:
                            continue
                        names = [str(n).strip() for n in np.atleast_1d(data)]
                        for n in names:
                            any_hit = True
                            sig = n.split('::')[-1]  # \TREE::TOP.T1:NAME -> NAME
                            readable = probe_read(conn, sig)
                            mark = 'READABLE' if readable else 'no-data'
                            print(f"      {n}  [{mark}]")
                    if not any_hit:
                        print("      （精确模式无命中）")
                        res = list_tree_nodes(conn, tree, shot,
                                              pattern_hint=['da', 'alpha', 'ha'])
                        if res is not None:
                            total, matched = res
                            print(f"  {tree}: 兜底全列：节点总数 {total}，"
                                  f"含 da/alpha/ha 的 {len(matched)} 个:")
                            for n in matched[:500]:
                                print(f"      {n}")

    print("\n请把以上输出发回，据此修正 fetch_dalpha.py 的 CANDIDATES。")


if __name__ == '__main__':
    main()
