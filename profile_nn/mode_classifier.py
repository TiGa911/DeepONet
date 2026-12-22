"""L/H 约束模式分类头（多任务扩展，PPCF 新研究）。

在剖面拟合模型的共享编码器潜向量 z 上挂接一个轻量分类头：
    z (B, hidden) → MLP(hidden→64→1) → logits (B, 1)
    P(H-mode) = sigmoid(logits)

设计原则：
  - ModeHead 默认不注册为模型子模块（模型 __init__ 中以普通属性
    self.mode_head = None 占位），因此旧版检查点（如 V4 JINST 模型）
    可以 strict load 且 state_dict 不含分类头参数。
  - 训练/评估时显式 attach（model.mode_head = ModeHead(hidden)），
    新检查点即包含 mode_head.net.* 参数。
  - forward_with_mode(x, mask) 由各模型类提供（见各 baseline 文件），
    返回 (y, logits)；原 forward 保持逐位不变。

用法示例（评估）：
    from profile_nn.model import ProfileNet_Te
    from profile_nn.mode_classifier import ModeHead

    model = ProfileNet_Te()
    model.mode_head = ModeHead(model.hidden)          # 显式挂接
    ckpt = torch.load('.../ProfileNet_Te.pt', map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    y, logits = model.forward_with_mode(x, mask)
    p_h = torch.sigmoid(logits)
"""

import torch
import torch.nn as nn


class ModeHead(nn.Module):
    """二元分类头：z → L/H logits。

    Args:
        hidden: 潜向量 z 的维度（与编码器 hidden 一致）
        mid: 中间层宽度（默认 64）
    """

    def __init__(self, hidden: int, mid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, mid),
            nn.ReLU(),
            nn.Linear(mid, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, hidden) → logits: (B, 1)"""
        return self.net(z)
