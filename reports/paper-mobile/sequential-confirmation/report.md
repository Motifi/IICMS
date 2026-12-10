# 初始顺序解码 MAPPO 独立确认

独立面板：场景 **107500–107519**，训练种子 **[593, 661, 743, 829, 947]**，四档速度 0/5/15/30 m/s；三种学习策略各训练 5 个种子 × 4 档速度，共 60 个模型。每个模型评估 20 个场景。每条轨迹连续 200 步、100 秒，主指标为实际交付、JT 去重后的系统 Sum Rate。代码、超参数与训练预算在开启此测试面板前冻结。

## 四档速度绝对速率（Mbps）

| 方法 | 0 m/s | 5 m/s | 15 m/s | 30 m/s |
|---|---:|---:|---:|---:|
| AP-track Transformer | 1553.28 | 1358.32 | 1136.29 | 895.96 |
| matched MLP | 1551.19 | 1357.61 | 1136.00 | 892.51 |
| paper MAPPO | 1066.31 | 947.84 | 807.18 | 648.72 |
| strong causal planner | 1603.76 | 1404.20 | 1190.47 | 915.92 |
| calibrated fixed action | 1556.28 | 1358.64 | 1136.19 | 889.64 |

## 假设检验

Transformer 相对论文版 MAPPO 的逐档配对区间下界大于零的速度为 0, 5, 15, 30 m/s。
这组差异包含训练目标、参数共享和解码规则的合计影响。匹配 MLP 与 Transformer 共享训练预算、奖励、输入历史和解码规则，二者之差用于评估 Actor 架构贡献。
在 0 m/s 下，Transformer 高于匹配 MLP 且 MLP 高于固定和因果搜索基线的排序未获三项逐项配对区间完整支持。
以匹配 MLP 为参照，整体斜率区间覆盖零，方向仍不确定。三个相邻速度差中，1 个同时区间完全高于零。

## 主对照：绝对差、相对差与配对 95% 区间

| 对照 | 速度 | Δ Mbps [95% CI] | 相对差 % [95% CI] |
|---|---:|---|---|
| AP-track Transformer − paper MAPPO | 0 | +486.97 [+373.07, +613.83] | +45.67% [+31.60, +64.65] |
| AP-track Transformer − paper MAPPO | 5 | +410.48 [+353.92, +469.69] | +43.31% [+35.38, +52.44] |
| AP-track Transformer − paper MAPPO | 15 | +329.11 [+277.46, +388.94] | +40.77% [+32.38, +51.88] |
| AP-track Transformer − paper MAPPO | 30 | +247.24 [+207.95, +291.21] | +38.11% [+30.34, +48.09] |
| AP-track Transformer − matched MLP | 0 | +2.09 [-0.23, +4.05] | +0.13% [-0.02, +0.26] |
| AP-track Transformer − matched MLP | 5 | +0.71 [+0.18, +1.26] | +0.05% [+0.01, +0.09] |
| AP-track Transformer − matched MLP | 15 | +0.29 [-0.48, +1.29] | +0.03% [-0.04, +0.11] |
| AP-track Transformer − matched MLP | 30 | +3.45 [+2.25, +4.97] | +0.39% [+0.25, +0.56] |
| AP-track Transformer − strong causal planner | 0 | -50.48 [-62.97, -39.99] | -3.15% [-3.91, -2.52] |
| AP-track Transformer − strong causal planner | 5 | -45.89 [-50.16, -41.88] | -3.27% [-3.56, -3.00] |
| AP-track Transformer − strong causal planner | 15 | -54.19 [-58.73, -49.71] | -4.55% [-4.89, -4.21] |
| AP-track Transformer − strong causal planner | 30 | -19.96 [-22.04, -17.71] | -2.18% [-2.42, -1.92] |
| matched MLP − strong causal planner | 0 | -52.57 [-64.46, -42.71] | -3.28% [-4.00, -2.69] |
| matched MLP − strong causal planner | 5 | -46.60 [-50.92, -42.57] | -3.32% [-3.61, -3.05] |
| matched MLP − strong causal planner | 15 | -54.47 [-59.10, -49.92] | -4.58% [-4.93, -4.23] |
| matched MLP − strong causal planner | 30 | -23.41 [-25.85, -20.88] | -2.56% [-2.84, -2.27] |
| AP-track Transformer − calibrated fixed action | 0 | -3.00 [-6.56, +0.74] | -0.19% [-0.43, +0.05] |
| AP-track Transformer − calibrated fixed action | 5 | -0.32 [-1.79, +1.46] | -0.02% [-0.13, +0.11] |
| AP-track Transformer − calibrated fixed action | 15 | +0.10 [-0.34, +0.53] | +0.01% [-0.03, +0.05] |
| AP-track Transformer − calibrated fixed action | 30 | +6.32 [+5.43, +7.26] | +0.71% [+0.61, +0.82] |
| matched MLP − calibrated fixed action | 0 | -5.09 [-9.77, -0.10] | -0.33% [-0.63, -0.01] |
| matched MLP − calibrated fixed action | 5 | -1.03 [-2.75, +0.92] | -0.08% [-0.20, +0.07] |
| matched MLP − calibrated fixed action | 15 | -0.19 [-1.52, +0.89] | -0.02% [-0.13, +0.08] |
| matched MLP − calibrated fixed action | 30 | +2.87 [+1.47, +4.12] | +0.32% [+0.17, +0.46] |

## 整体趋势、相邻同时区间与非正场景

| 对照 | 斜率 [95% CI] | 0→5 同时区间 | 5→15 同时区间 | 15→30 同时区间 | 四档合计持平或负增益/总配对 |
|---|---|---|---|---|---:|
| AP-track Transformer − paper MAPPO | -7.65 [-10.93, -4.57] | -76.50 [-215.60, +73.06] | -81.37 [-131.07, -40.55] | -81.87 [-133.48, -44.85] | 0/400 |
| AP-track Transformer − matched MLP | +0.06 [-0.01, +0.14] | -1.38 [-3.70, +1.54] | -0.42 [-1.28, +0.58] | +3.16 [+1.29, +5.09] | 99/400 |
| AP-track Transformer − strong causal planner | +0.93 [+0.66, +1.28] | +4.59 [-6.61, +18.60] | -8.30 [-12.08, -4.28] | +34.22 [+29.02, +39.43] | 400/400 |
| matched MLP − strong causal planner | +0.88 [+0.61, +1.20] | +5.97 [-4.58, +19.16] | -7.87 [-11.60, -3.76] | +31.06 [+25.59, +36.74] | 400/400 |
| AP-track Transformer − calibrated fixed action | +0.29 [+0.17, +0.40] | +2.68 [-1.56, +6.71] | +0.42 [-1.70, +2.03] | +6.22 [+4.94, +7.73] | 184/400 |
| matched MLP − calibrated fixed action | +0.23 [+0.08, +0.37] | +4.06 [-1.96, +9.63] | +0.85 [-1.31, +2.63] | +3.06 [+0.79, +5.68] | 202/400 |

## Transformer 与匹配 MLP 的逐轨迹结果

每档 5 个训练种子 × 20 个场景。逐对差值在 ±1e−8 Mbps 内计为持平。

| 速度 (m/s) | 胜 | 平 | 负 | 最小差值 (Mbps) | 对应训练种子 / 场景 |
|---:|---:|---:|---:|---:|---|
| 0 | 79 | 0 | 21 | -18.30 | 593 / 107500 |
| 5 | 73 | 0 | 27 | -3.18 | 743 / 107511 |
| 15 | 55 | 0 | 45 | -3.36 | 743 / 107511 |
| 30 | 94 | 0 | 6 | -1.49 | 661 / 107508 |

## 静止时的均值排序

0 m/s 的实测均值排序为 **strong causal planner > calibrated fixed action > AP-track Transformer > matched MLP > paper MAPPO**。上表给出六组预登记对照的配对区间。

## 训练数据额外成本与测时限制

单列训练数据额外成本：`16 x 200 slots per speed; 10 sampled slots per scene with Monte Carlo coordinate-action labels; both sequential methods reuse the same fitted ridge`；教师训练场景 `[410000, 410001, 410002, 410003, 410004, 410005, 410006, 410007, 410008, 410009, 410010, 410011, 410012, 410013, 410014, 410015]`。Transformer 和匹配 MLP 共用冻结的顺序解码规则和 ridge 分数。论文版 MAPPO 按原策略执行。

因果搜索基线从已到达的集中式报告生成 8 对信道样本，每个决策步对 30 个 UE 和九个合法动作做一轮坐标搜索，共评分 271 个联合配置。固定策略按速度依次为 CB-L5、CB-L5、CB-L5、NC。所有方法共用论文口径的快层与逐 AP 前传结算。

planner 的逐场 wall-clock 均值/P95 延迟在 `scenarios.csv` 中归档；共 80 条轨迹，其中 49 条至少一次超时。超过 500 ms 的决策合计 1456/16000 次，吞吐按这些决策实际执行的结果计算。固定策略的决策延迟未单独计时，该列留空。

本次独立测试覆盖五个训练种子、二十个场景和四个离散速度。两个学习策略间的区间按训练种子和场景配对重抽样。固定策略与搜索策略各在每档每场执行一次，与它们比较时只对学习策略重抽训练种子，同一场景复用同一份基线结果。延迟在本机测量。

## 生成文件

- `summary.json`：六对主对照的复算结果，逐字段核对，数值容差为 1e-8 × max(1, 两值的绝对值)
- `scenarios.csv`：逐场模式占比、CSI 年龄、前传诊断和基线延迟；基线缺失字段留空
- `learning-curves.csv`、`training-curves.pdf/png`：5 个训练种子的训练曲线，CSV 同时保存每 400 环境步的采样和更新实测秒数。选模使用预登记的最后一步。
- `sum-rate-vs-speed.pdf/png`：四档速度的 100 秒平均 Sum Rate
- `paired-gains.pdf/png`：Transformer 相对两种 MAPPO 对照的增益与配对 95% 区间
- `scenarios.csv` 的九个动作列记录每场 6000 次 UE 决策的模式和对应簇规模计数。

[按方法和速度汇总的诊断](diagnostics-by-speed.csv)给出三种模式与九个联合动作占全部 UE 决策的比例。前传负载和 CSI 年龄按等长轨迹取平均。顺序解码器的 CSI 列先对每步的 P95 取时间平均，论文版 MAPPO 则先在每条轨迹内汇集年龄样本计算 P95。

## 在仓库根目录复现

冻结的源码见 [source.zip](source.zip)，其中 94 个文件逐项对应 [freeze.json](freeze.json) 的 SHA-256。复现时保留归档的原始换行。训练教师数据与已拟合的 ridge 参数分别来自 [开发集教师数据](https://github.com/Motifi/IICMS/blob/a6efa0f/reports/paper-mobile/development/causal-teacher-data.zip) 和[解码器归档](https://github.com/Motifi/IICMS/blob/a6efa0f/reports/paper-mobile/development/sequential-credit/policies.zip)。

```powershell
python scripts/confirm_sequential_decoder.py freeze
python scripts/confirm_sequential_decoder.py evaluate --jobs 3
python scripts/confirm_sequential_baselines.py --run analysis_outputs/paper_mobile/sequential_confirmation_107500
python scripts/confirm_sequential_decoder.py report
python scripts/export_sequential_confirmation.py --run analysis_outputs/paper_mobile/sequential_confirmation_107500 --out reports/paper-mobile/sequential-confirmation
```

## 本机每 400 个环境步的训练耗时

各方法取四档速度、五个种子、每条训练曲线 24 次更新的平均值。本次固定取最后一步，未进行中途选模或为选模追加评估轨迹。CPU 负责策略和 NumPy 无线仿真，实验单元并发运行，表中为每个单元的实测墙钟秒数。

| 方法 | rollout 秒 | PPO 更新秒 |
|---|---:|---:|
| paper MAPPO | 2.70 | 0.43 |
| matched MLP | 2.88 | 1.17 |
| AP-track Transformer | 3.48 | 4.23 |
