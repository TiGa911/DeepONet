# PPCF 小论文撰写计划（模式辨识研究）

> 2026-12-14 制定。学位论文流程暂缓，切换至此。

## 一、现状盘点（2026-12-14 实测）

| 项 | 状态 |
|----|------|
| Phase 1 模型扩展（ModeHead/_encode/_decode/forward_with_mode） | ✅ 完成，门控 15/15 |
| Phase 2 数据管道 + train_mode.py | ✅ 完成，冒烟通过 |
| Phase 4 评估脚本（eval + 三图生成器） | ✅ 完成，语法/工具冒烟通过 |
| **训练标签 h98_index.csv** | ❌ 未生成（服务器步骤未跑） |
| **多任务模型（20 个）** | ❌ 未训练（profile_nn_models_mode/ 仅有本地冒烟残留 ProfileNet_Te.pt） |
| **评估产物 mode_classification.csv** | ❌ 不存在 |
| Dα 信号 | ❌ 已放弃（探测结论见 优化记录.md 十五节）→ 验证改为 H98(t) 交叉验证 + 台基陡度 |

**结论：论文的 Results 部分目前无数据，写作计划按"先结果后成文"设计。**

## 二、前置结果链（必须先跑通，约 1-2 天服务器时间）

```
① python3 paper/label_h98.py --data ./profile_nn_data --output ./profile_nn_data/h98_index.csv
     门控：打印 H/L 计数（H≈18%）
② pytorch_run python -m profile_nn.train_mode --datatype Te --arch all \
      --init-from ./profile_nn_models --output ./profile_nn_models_mode --epochs 300
   （ne 同；线性探针 10 次输出到 _probe/ 分目录）
     门控：val AUC ≥ 0.85；微调回归 total 与 V4 差 <5%
③ 取回：h98_index.csv、profile_nn_models_mode/、profile_nn_models_mode_probe/
④ python paper/eval_mode_classifier.py → mode_classification.csv + 指标表
     门控：集成 P(H) 与 H98 分组一致；平衡准确率/AUC 合理
⑤ python paper/generate_mode_figures.py → 三张图
```

详细命令见 `paper/deploy_mode_study.md`。

## 三、论文结构与写作分工

**文件**：`paper/manuscript_ppcf.tex`（`\documentclass[12pt]{iopart}`，IOP 数值文献体例，与 JINST 版共用 41 条文献库，需获取 iopart.cls）

**建议标题**：Confinement-mode classification from profile shape alone: multi-task DeepONet encoders for EAST $T_e$ and $n_e$ profiles validated by $H_{98}$

| 部分 | 内容 | 可否现在起草 |
|------|------|:---:|
| Abstract | 物理前提（剖面形状携带模式信息）→ 多任务方法 → 结果数字 → 意义 | ✅ 除数字外 |
| 1 Introduction | 剖面拟合背景（JINST 工作为上下文）；物理前提：台基签名；**先行工作差异化段落（必含）**：Deng et al. NF 2025（Dα+Mirnov 作输入）、INIS HFMTL（4 路 Dα+45 信号）——本文仅用剖面形状、Dα 类快信号不参与；贡献三条 | ✅ 全部 |
| 2 Method | 2.1 标签（H98≥0.7 口径、h98_index.csv、unknown 掩码）；2.2 多任务架构（共享 z → ModeHead，L = L_PC + λ_cls·BCE，pos_weight）；2.3 训练协议（V4 微调 lr=1e-4 + 线性探针基线 + 选型仅限完整损失的理由）；2.4 验证设计（H98(t) 时间迹交叉验证 + 台基陡度可解释性；Dα 不可用的说明一句带过） | ✅ 全部 |
| 3 Results | 3.1 分类指标（val 集 acc/AUC 为主指标 + 测试集 24 有标签点混淆矩阵）；3.2 集成与逐架构对比；3.3 H98(t) vs P(H) 时间演化交叉验证；3.4 可解释性（陡度 Spearman r、显著性） | ❌ 待结果链④⑤ |
| 4 Discussion | 剖面形状独自携带模式签名（陡度是物理载体）；应用（自动模式标注、H 模数据库筛选）；与先行工作的关系；局限（33 点测试集、阈值口径、训练集 H 模为主→测试 L 模为 OOD） | ⚠️ 框架可写 |
| 5 Conclusion | 结论三条 + 展望 | ❌ 待结果 |

**图表清单**：
- 复用：测试集表（表 1，可加 P(H) 预测列）
- 新图：① 分类性能（混淆矩阵 + 逐架构 acc/AUC）；② H98(t) vs P(H) 逐炮对照（替代原 Dα 验证图）；③ 台基陡度 vs P(H) 散点（Spearman r）
- 可选：架构图改绘（加分类头分支，复用 fig1_architecture.tex 改副本）

## 四、写作执行顺序

1. **现在**（无结果依赖）：起草 manuscript_ppcf.tex 骨架——标题/摘要模板/引言全文/方法全文/讨论框架/文献表（IOP 体例 + 新增：Deng 2025 NF、HFMTL INIS、Dα 诊断文献可省）
2. **结果链跑通后**：填入 3 章数字与图 → 完善摘要数字 → 讨论收尾 → 编译定稿
3. 定稿后按 JINST 版经验做投稿合规自查（IOP/PPCF：AI 声明在致谢、关键词、图分辨率 ≥300dpi）

## 五、风险

- val AUC < 0.85 → 先看线性探针结果（若探针高而微调低：λ_cls 降或纯探针）；pos_weight 已自动
- 微调回归漂移 >5% → λ_cls 0.5→0.1 重跑
- 测试集 24 有标签点过小 → 论文主指标用 val 集，测试集数字以集成口径呈现（已在评估脚本中实现）
- iopart.cls 未安装 → 从 IOP 官网获取放 paper/，或先用 jinstpub 排版后期切换
