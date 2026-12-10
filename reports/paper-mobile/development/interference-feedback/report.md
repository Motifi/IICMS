# 干扰反馈开发实验：配对汇总

输入为 256 个 cell（4 速度 × 2 训练种子 × 8 场景 × 2 个 Actor × 2 个 feedback），每轨 200 步（100 秒）。所有 rate 均为有限非负值，digest 与已注册 matched-reference 轨迹逐场一致。
四个对照均使用同一套 64 个场景配对（每对照 4×2×8），区间由 `report_paper_pairs.compute` 的配对重抽样给出。

## 每速度配对差（treatment − reference，Mbps [95% CI]）

| 对照 | 0 m/s | 5 m/s | 15 m/s | 30 m/s | 斜率（Mbps/(m/s)）[95% CI] |
|---|---|---|---|---|---|
| enriched Transformer vs enriched matched MLP | +5.73 [+1.70, +10.14] | +2.32 [+1.12, +3.92] | +1.83 [-0.31, +4.16] | -2.47 [-5.80, +0.51] | -0.24 [-0.38, -0.07] |
| enriched Transformer vs ablated Transformer | -0.45 [-1.02, +0.10] | -0.09 [-0.46, +0.32] | +0.16 [-0.44, +0.78] | -0.03 [-0.59, +0.59] | +0.01 [-0.02, +0.04] |
| enriched matched MLP vs ablated matched MLP | -0.24 [-0.74, +0.20] | +0.17 [-0.23, +0.74] | +0.36 [-0.04, +0.89] | -0.08 [-0.77, +0.72] | +0.00 [-0.02, +0.03] |
| enriched Transformer vs paper original | +639.11 [+489.63, +787.18] | +494.27 [+329.75, +678.13] | +339.13 [+308.16, +368.08] | +245.97 [+232.80, +257.38] | -12.46 [-18.07, -6.95] |

## 趋势与配对

斜率是四个速度点对速度的线性趋势；相邻差与族系区间见 `paired.json` 中每个对照的 `adjacent_mbps`、`adjacent_ci95` 和 `adjacent_familywise_ci95`。区间按训练种子与场景配对重抽样，不能把单条轨迹内的 200 个决策步当作独立重复。

## 额外训练与覆盖成本

每档速度用 16 条额外训练轨迹（3200 步）采集 160 个时隙，在每个时隙回放 30 个 UE 的各 9 种动作。两种 Actor、有无干扰反馈的两种估计器共用这些标签和原有 PPO 训练预算。另用四条轨迹作离线诊断。论文原版未使用这些额外的训练数据和回放计算，故该对照在 `paired.json` 中标记为 `budget_equivalent=false`。

输入校验与对照实现：`scripts/report_paper_interference_feedback.py`；逐场配对见 `scenes.csv`，完整 summary 见 `paired.json`。
