# -*- coding: utf-8 -*-
"""
infer_dropout.py — MC Dropout 预测区间（学位论文 5.3.2，本地推理）

对 profile_nn_models_dropout/ 中的 dropout 模型做 M 次蒙特卡洛前向
（model.train() 保持 dropout 激活），输出逐点均值与 5%--95% 分位区间，
并汇总区间宽度统计。可单独运行（测试集剖面）或供 compute_ensemble_uq 调用。

用法:
  python -m profile_nn.infer_dropout --models ./profile_nn_models_dropout \
      --results ./paper/paper_results --out ./paper/paper_results/mc_dropout.csv \
      --mc 100
"""

import os
import sys
import csv
import json
import argparse
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCRIPT_DIR)

from profile_nn.model import ProfileNet_Te, ProfileNet_ne
from profile_nn.lstm_baseline import LSTMProfileNet_Te, LSTMProfileNet_ne
from profile_nn.transformer_baseline import TransformerProfileNet_Te, TransformerProfileNet_ne
from profile_nn.cnn_deeponet import CNNDeepONet_Te, CNNDeepONet_ne
from profile_nn.cnn_baseline import scatter_to_grid
from profile_nn.train_dropout import insert_dropout_before_last_linear

BUILDERS = {
    'ProfileNet': {'Te': ProfileNet_Te, 'ne': ProfileNet_ne},
    'LSTM': {'Te': LSTMProfileNet_Te, 'ne': LSTMProfileNet_ne},
    'Transformer': {'Te': TransformerProfileNet_Te, 'ne': TransformerProfileNet_ne},
    'CNNDeepONet': {'Te': CNNDeepONet_Te, 'ne': CNNDeepONet_ne},
}
PREFIXES = ['ProfileNet', 'LSTM', 'Transformer', 'CNNDeepONet']


def load_model(path, arch, diag):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sd = ckpt['model_state_dict']
    if arch == 'Transformer':
        max_len = sd['encoder.pos_embed'].shape[1]
        hidden = sd['encoder.pos_embed'].shape[2]
        model = BUILDERS[arch][diag](hidden=hidden, max_len=max_len)
    else:
        model = BUILDERS[arch][diag]()
        # 复现训练时的注入结构（Linear 包进 Sequential → 键名 mlp.4.1.*），保证严格加载
        insert_dropout_before_last_linear(model.encoder, p=0.1)
    model.load_state_dict(sd, strict=True)
    model.eval()  # 推理主体用 eval；MC 循环内切 train()
    return model


def mc_predict(model, X, mask, diag, mc=100, seed=0):
    """M 次随机前向，返回 (mean, p05, p95) 与各次预测。

    mask=None 表示网格输入（CNN-DeepONet，forward 只吃 x_grid）。"""
    torch.manual_seed(seed)
    preds = []
    model.train()  # 激活 dropout
    with torch.no_grad():
        for _ in range(mc):
            y = model(X) if mask is None else model(X, mask)
            preds.append(y.cpu().numpy())
    model.eval()
    stack = np.array(preds)  # (M, 1, 201)
    return (stack.mean(axis=0)[0], np.percentile(stack, 5, axis=0)[0],
            np.percentile(stack, 95, axis=0)[0])


def discover_points(results_dir):
    pts = []
    for shot_name in sorted(os.listdir(results_dir)):
        shot_path = os.path.join(results_dir, shot_name)
        if not os.path.isdir(shot_path):
            continue
        try:
            shot = int(shot_name)
        except ValueError:
            continue
        for td in sorted(os.listdir(shot_path)):
            if not td.endswith('s'):
                continue
            raw = os.path.join(shot_path, td, 'raw', 'scatter_Te.npz')
            if os.path.exists(raw):
                with open(os.path.join(shot_path, td, 'metadata.json')) as f:
                    mode = json.load(f).get('plasma_mode', 'unknown')
                pts.append((shot, td, mode))
    return pts


def main():
    parser = argparse.ArgumentParser(description='MC Dropout 预测区间')
    parser.add_argument('--models', type=str, default='./profile_nn_models_dropout')
    parser.add_argument('--results', type=str, default='./paper/paper_results')
    parser.add_argument('--out', type=str, default='./paper/paper_results/mc_dropout.csv')
    parser.add_argument('--mc', type=int, default=100)
    args = parser.parse_args()

    rows = []
    for arch in PREFIXES:
        for diag in ('Te', 'ne'):
            path = os.path.join(args.models, f'{arch}_{diag}_dropout.pt')
            if not os.path.exists(path):
                print(f'[WARN] 缺 {path}，跳过')
                continue
            model = load_model(path, arch, diag)
            for shot, td, mode in discover_points(args.results):
                raw = os.path.join(args.results, str(shot), td, 'raw',
                                   f'scatter_{diag}.npz')
                if not os.path.exists(raw):
                    continue
                d = np.load(raw)
                rho = np.asarray(d['rho'], dtype=np.float32)
                y = np.asarray(d['y'], dtype=np.float32)
                if diag == 'Te':
                    # TS 原始数据为 eV，模型输入为 keV（与 infer.py/infer_cnn_deeponet.py
                    # 各推理入口的 eV→keV 转换一致）
                    y = y / 1000.0
                if arch == 'CNNDeepONet':
                    # 网格输入：散点 → 201 点网格 [值, 掩码] 双通道
                    gv, gm = scatter_to_grid(rho, y)
                    X = torch.from_numpy(np.stack([gv, gm])).unsqueeze(0)
                    mask = None
                else:
                    X = torch.from_numpy(np.stack([rho, y], axis=-1)).unsqueeze(0)
                    mask = torch.ones(1, len(rho), dtype=torch.bool)
                mean, p05, p95 = mc_predict(model, X, mask, diag, mc=args.mc)
                half_width = (p95 - p05) / 2.0
                rho_g = np.linspace(0, 1, len(half_width))  # 输出网格（201 点）
                rows.append({
                    'arch': arch, 'diag': diag, 'shot': shot, 'time_dir': td,
                    'mode': mode,
                    'band_mean': float(np.mean(half_width)),
                    'band_core': float(np.mean(half_width[rho_g < 0.85])),
                    'band_edge': float(np.mean(half_width[rho_g >= 0.85])),
                    'band_max': float(np.max(half_width)),
                    'pred_core_mean': float(np.mean(mean[rho_g < 0.85])),
                    'pred_edge_mean': float(np.mean(mean[rho_g >= 0.85])),
                })
            print(f'{arch}_{diag}: {sum(1 for r in rows if r["arch"]==arch and r["diag"]==diag)} 点')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'CSV: {args.out}')

    # 汇总
    for arch in PREFIXES:
        for diag in ('Te', 'ne'):
            sub = [r for r in rows if r['arch'] == arch and r['diag'] == diag]
            if sub:
                bw = np.mean([r['band_mean'] for r in sub])
                be = np.mean([r['band_edge'] for r in sub])
                print(f'{arch:12s} {diag}: 区间半宽均值 {bw:.4f}, 边缘 {be:.4f} (n={len(sub)})')


if __name__ == '__main__':
    main()
