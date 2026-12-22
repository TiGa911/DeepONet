# 模式辨识研究（PPCF 新工作）服务器部署说明

L/H 模式分类 + Dα 验证研究的服务器端操作手册。本地代码已完成（Phase 1/2 门控与冒烟全部通过），
本文件说明：需要上传哪些文件、按什么顺序运行、每步如何验证、最后取回哪些产物。

---

## 一、上传文件清单（10 个文件）

所有路径均为仓库根目录 `fit/` 下的相对路径，服务器目标为 `~/fit/` 下同名路径。

| # | 本地源文件 | 服务器目标 | 性质 |
|---|-----------|-----------|------|
| 1 | `profile_nn/mode_classifier.py` | `profile_nn/mode_classifier.py` | 新增：分类头 ModeHead |
| 2 | `profile_nn/train_mode.py` | `profile_nn/train_mode.py` | 新增：多任务训练脚本 |
| 3 | `profile_nn/model.py` | `profile_nn/model.py` | 修改：_encode/_decode 拆分 + forward_with_mode（向后兼容） |
| 4 | `profile_nn/lstm_baseline.py` | `profile_nn/lstm_baseline.py` | 修改：同上 |
| 5 | `profile_nn/transformer_baseline.py` | `profile_nn/transformer_baseline.py` | 修改：同上 |
| 6 | `profile_nn/cnn_deeponet.py` | `profile_nn/cnn_deeponet.py` | 修改：同上 |
| 7 | `profile_nn/cnn_baseline.py` | `profile_nn/cnn_baseline.py` | 修改：同上 + GridDataset 标签透传 |
| 8 | `profile_nn/dataset.py` | `profile_nn/dataset.py` | 修改：h98 标签管道（向后兼容） |
| 9 | `paper/fetch_dalpha.py` | `paper/fetch_dalpha.py` | 新增：Dα 信号拉取与探测 |
| 10 | `paper/annotate_dalpha_transitions.py` | `paper/annotate_dalpha_transitions.py` | 新增：转换时刻标注 |
| 11 | `paper/probe_dalpha_trees.py` | `paper/probe_dalpha_trees.py` | 新增：Dα 信号位置诊断（候选全部失败时用） |

**无需上传**：`paper/eval_mode_classifier.py`、`paper/generate_mode_figures.py`（本地评估用）；
`paper/paper_results/`（测试集元数据，本地已存在，与服务器互不依赖）；
`manuscript_jinst.tex` 等四版论文（本次研究不动）。

**上传示例**（在 Windows 侧执行，注意保持目录结构）：
```bash
scp profile_nn/mode_classifier.py profile_nn/train_mode.py \
    profile_nn/model.py profile_nn/lstm_baseline.py profile_nn/transformer_baseline.py \
    profile_nn/cnn_deeponet.py profile_nn/cnn_baseline.py profile_nn/dataset.py \
    user@server:~/fit/profile_nn/
scp paper/fetch_dalpha.py paper/annotate_dalpha_transitions.py \
    user@server:~/fit/paper/
```

**上传后自检（服务器上）**：
```bash
cd ~/fit
python3 -c "
from profile_nn.mode_classifier import ModeHead
from profile_nn.dataset import collate_fn_with_mode, load_h98_labels
import profile_nn.train_mode
print('imports OK')"
```

---

## 二、运行步骤（按顺序，每步含验证门）

### 步骤 1：生成训练标签 CSV（约 10 分钟）

```bash
cd ~/fit
python3 paper/label_h98.py --data ./profile_nn_data \
    --output ./profile_nn_data/h98_index.csv
```

**验证门**：脚本末尾打印各诊断统计，确认
- 总样本 ≈ 3550（4001 减 450 合成）
- Te ≈ 1736 / ne ≈ 995 / Ti ≈ 820
- H 比例 ≈ 18%（该比例决定 pos_weight，记录备用）

### 步骤 2：拉取 7 炮 Dα 信号

```bash
cd ~/fit
mkdir -p paper/paper_results/dalpha
python3 paper/fetch_dalpha.py \
    --shots 156005 156010 156100 156400 156900 158100 158500 \
    --output ./paper/paper_results/dalpha
```

**验证门**：
- `fetch_status.json` 中 ≥4/7 炮 `"ok": true`
- 每个成功炮输出一行 `[OK] 最优: <tree>\<signal>`，记录实际信号名（备论文逐炮可用性表）
- 若有炮失败，可编辑 `fetch_dalpha.py` 的 `CANDIDATES` 列表追加候选后重跑

### 步骤 3：标注转换时刻 + 人工复核

```bash
cd ~/fit
python3 paper/annotate_dalpha_transitions.py \
    --dalpha-dir ./paper/paper_results/dalpha
```

**验证门**：
- 每炮生成 `{shot}_dalpha_annot.png` 与 `{shot}_transitions.json`
- **人工复核每张 PNG**：确认 LH（突降沿）与 HL（回升沿）标记合理；
  与 H98(t) 曲线（绿线）对照——重点核对 156900（H98 沿用值）与 158500（无 energy_east 树）
- 需要修正时直接编辑对应 `transitions.json`（格式 `[{"t": 3.123, "type": "LH"}, ...]`）

### 步骤 4：多任务训练（20 次）

**前置**：确认 `pytorch_run` 别名已配置（HPC SDK libgomp 冲突处理，见 CLAUDE.md）。
若未配置：
```bash
alias pytorch_run='env LD_LIBRARY_PATH=$(echo $LD_LIBRARY_PATH | tr ":" "\n" | grep -v hpc_sdk | tr "\n" ":") python3'
```

**4a. 微调（5 架构 × Te/ne = 10 次，每次约 1–3 小时，建议后台并行 3–4 个）**：
```bash
cd ~/fit
pytorch_run python -m profile_nn.train_mode --data ./profile_nn_data \
    --datatype Te --arch all --init-from ./profile_nn_models \
    --output ./profile_nn_models_mode --epochs 300 &
pytorch_run python -m profile_nn.train_mode --data ./profile_nn_data \
    --datatype ne --arch all --init-from ./profile_nn_models \
    --output ./profile_nn_models_mode --epochs 300 &
wait
```

**4b. 线性探针（另 10 次，每次约 10–20 分钟）**：
```bash
pytorch_run python -m profile_nn.train_mode --data ./profile_nn_data \
    --datatype Te --arch all --init-from ./profile_nn_models \
    --freeze-encoder --output ./profile_nn_models_mode --epochs 100 &
pytorch_run python -m profile_nn.train_mode --data ./profile_nn_data \
    --datatype ne --arch all --init-from ./profile_nn_models \
    --freeze-encoder --output ./profile_nn_models_mode --epochs 100 &
wait
```

**验证门**（每个 `.pt` 检查点输出末尾）：
- 微调：验证回归 total 与 V4 基线差 <5%（脚本打印 `best_metrics` 与验证 total；
  若明显漂移，把 `--lambda-cls` 降到 0.1 重跑）
- 全部：`val_auc ≥ 0.85`（大概率高于此值）、`val_acc` 记录在案
- 输出目录应有 20 个 `.pt`：`{ProfileNet,LSTM,Transformer,CNNDeepONet,CNN}_{Te,ne}.pt` 各 2 份
  （微调与探针同名！**必须分目录存放**——建议 `--output ./profile_nn_models_mode` 与
  `--output ./profile_nn_models_mode_probe` 分开）

> ⚠️ 注意：4a 与 4b 输出文件名相同，务必使用不同 `--output` 目录，避免互相覆盖。
> 后续本地评估默认读取 `./profile_nn_models_mode/`（微调模型）；探针模型作为消融对照单独评估。

---

## 三、取回清单（scp 回 Windows 本地）

```bash
# ① 训练标签
scp -r user@server:~/fit/profile_nn_data/h98_index.csv ./profile_nn_data/
# ② 微调模型（10 个）与探针模型（10 个）
scp user@server:~/fit/profile_nn_models_mode/*.pt ./profile_nn_models_mode/
scp user@server:~/fit/profile_nn_models_mode_probe/*.pt ./profile_nn_models_mode_probe/
# ③ Dα 数据（npz + json + png）
scp -r user@server:~/fit/paper/paper_results/dalpha ./paper/paper_results/
```

## 四、本地后续步骤（取回后）

```bash
cd ~/fit  # Windows 本地
# ① 测试集分类评估 → mode_classification.csv + 指标表
python paper/eval_mode_classifier.py --models ./profile_nn_models_mode
# ② 三张图（Dα 验证 / 分类性能 / 可解释性）
python paper/generate_mode_figures.py
# ③ 达标后撰写 manuscript_ppcf.tex（IOP iopart 体例）
```

**最终验证门**：
- 集成 P(H) 在 Dα 标注转换时刻 ±50–100 ms 内翻转（fig_dalpha_validation）
- 台基陡度 vs P(H) 的 Spearman r 为正且较大（fig_interpretability）
- 混淆矩阵对角占优（fig_classification）

## 五、注意事项

1. **HPC SDK 环境变量**：所有导入 torch 的脚本必须经 `pytorch_run`（见上）。
2. **向后兼容**：上传的 5 个模型文件与 dataset.py 对旧代码（train.py、infer*.py、
   ONETWO 管道）完全兼容（本地门控已验证 15/15 检查点 strict load、前向逐位一致）——
   服务器上原有训练与推理流程不受影响。
3. **Dα 信号名不确定**：步骤 2 的探测会打印每炮实际命中的 (tree, signal)，
   2025 年炮（158100/158500）可能缺失——结果记录在 fetch_status.json，
   论文中按逐炮可用性如实说明。
4. **锂化壁效应**：Dα 绝对幅度被抑制，转换检测只依赖**沿时刻**（算法已按此设计），
   不要用幅度阈值手工标注。
5. 训练期间不要动 `profile_nn_models/`（V4 原模型，微调的初始化来源）。
