# -*- coding: utf-8 -*-
"""
make_training_history_figure.py — 学位论文 3.4 图：V4 训练损失曲线
（五架构 Te 的验证总损失 vs 轮次，从各检查点 history 提取）
输出 paper/paper_results/figures/fig_training_history.png
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, 'profile_nn_models')
OUT = os.path.join(HERE, 'paper_results', 'figures', 'fig_training_history.png')

ARCHS = [('ProfileNet_Te', 'ProfileNet', '#4477AA'),
         ('LSTM_Te', 'LSTM', '#EE7733'),
         ('Transformer_Te', 'Transformer', '#009988'),
         ('CNNDeepONet_Te', 'CNN-DeepONet', '#CC3311'),
         ('CNN_Te', 'CNN-1D', '#888888')]

fig, ax = plt.subplots(figsize=(7, 3.6))
for fname, label, color in ARCHS:
    p = os.path.join(MODELS, fname + '.pt')
    ckpt = torch.load(p, map_location='cpu', weights_only=False)
    va = [v['total'] for v in ckpt['history']['val']]
    ax.plot(np.arange(1, len(va) + 1), va, color=color, lw=1.2, label=label)

ax.set_xlabel('epoch')
ax.set_ylabel(r'validation total loss ($T_e$)')
ax.set_yscale('log')
ax.legend(fontsize=8, frameon=False, ncol=2)
ax.set_title('V4 training curves: validation loss vs epoch (Te)', fontsize=10)
ax.tick_params(labelsize=8)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200)
print('saved:', OUT)
for fname, label, _ in ARCHS:
    va = [v['total'] for v in torch.load(os.path.join(MODELS, fname + '.pt'),
                                         map_location='cpu', weights_only=False)['history']['val']]
    print(f'{label:15s} epochs={len(va):4d} min={min(va):.4f} final={va[-1]:.4f}')
