# 移动 cell-free 网络的硬 QoS 候选动作实验

在冻结的前传和用户速率需求下，本次开发实验回答两个问题。固定 CB-L5 失守时，改变模式或协作簇是否能救回该时隙？决策时已到达的报告能否让策略找到这些动作，让整条轨迹达标并提高交付速率？

## 目标与信息

每 0.5 秒为 30 个 UE 选择 NC、CB-L2…L5 或 JT-L2…L5，快层预编码和前传结算共用。主条件为 30 AP、4 天线/AP、20 MHz、15 m/s。每 AP 下行承载容量在 150–300 Mbps 抽取，每个 UE 的保底需求在 0.1–0.5 Mbps 抽取。两者在一条轨迹内固定。这组开发参数与参考论文的 50–200 Mbps、2–20 Mbps 有别。原式、信道和投影规则见 [PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md) 和 [HARD_QOS.md](HARD_QOS.md)。

目标是 200 个连续时隙的实际交付 Sum Rate 平均值。每个时隙都检查全部 UE 的交付速率和每个服务 AP 的实际负载。JT 在每个服务 AP 上占用一份前传，在系统和速率里每个 UE 计一次。表中同时给出整轨可行数、全员达标时隙数和无条件吞吐。条件均值的分母为该方法通过的轨迹数；跨方法比较条件吞吐时应取共同可行的场景。

若 \(u_k\) 是空口速率、\(S_{km}\) 表示 AP 服务该 UE、\(d_m=\sum_k S_{km}u_k\)，则当前等比例限速器下最弱用户的交付/需求比等于

$$
M=\min_{m:\exists k\;S_{km}=1}
\left[\min\!\left(1,\frac{C_m}{\xi d_m}\right)
\min_{k:S_{km}=1}\frac{u_k}{q_k}\right].
$$

零请求负载取缩放因子 1。用真实空口速率代入时，该式是结算恒等式。决策时只能用已经到达的观测估计其中的量。物理评分器分别拟合 UE 空口速率和 AP 请求负载的分位数，候选满足估计的 \(M\ge1\) 时按预计吞吐排序。分位数的边际覆盖率无法保证所选联合动作在真实信道上达标。

## 训练与开发分工

| 场景种子 | 用途 |
|---|---|
| 511000–511047 | 训练预测器和近邻库，并在九种固定策略中按整轨、时隙、吞吐依次选出初始策略 NC |
| 512000–512015 | 选预测器权重和干预门限，目标为基准可行时隙约 5% 的误报率 |
| 513000–513019 | 第一组开发场景，诊断机会、物理打分、AP 和速度迁移 |
| 514000–514019 | 冻结策略的第二组开发场景，确认用户提名、动作选择与闭环结果 |

训练、验证和第一组开发的每条 200 步轨迹抽取第 4、14、…、194 步（从零计数）。每次用同一组估计与实际信道结算九个单 UE 和四个双 UE 动作。共 21,840 个标签，逐个检查最弱用户比值与实际交付的一致性。原始候选目标在“最新报告中最低裕量用户”和轮换用户之间切换。所有涉及真实结果的分支只在离线计分或动作执行后调用。用于决策的 UE/AP 历史按 AP 身份对齐并显式标出缺测。

直接风险模型含基准失守、给定失守时各动作救回、给定达标时各动作破坏三类输出。当前帧 MLP、四帧 MLP、四帧 Transformer 使用相同风险头、训练样本和更新数，参数为 10,894、10,897、10,899；每种均集成种子 211、419 的两个模型。近邻贪心按当前报告取 32 个训练邻居，在九个或十三个候选中优先最大化估计全员达标概率。另一个模型搜索对每个候选共用八组随机生成的信道，读取额外的已到达全网大尺度增益及相关性。该搜索具有更丰富的观测，适合作为参照。

## 开发结果

在第一组的 400 个抽查时隙中，CB-L5 触发前传限速 85 次，平均每时隙损失 6.89 Mbps，超容量请求占所有 AP×时隙的 0.86%。但 33 个全员 QoS 失守时隙在限速前就已有用户空口速率不足。固定同一套信道与快层，离线枚举指定用户有 8/33 次可救，放开用户提名后有 32/33 次可救；所有 32 次都存在直接改失守用户动作的解。当前帧 MLP 和四帧 Transformer 在验证集门限下只救回同一例。

在第二组的固定 CB-L5 路径上，共有 308 个失守时隙。已报服务/需求最低规则、当前帧学习提名、四帧学习提名分别在 57、56、31 次中选中实际失守用户。固定相同动作打分器，去掉门限的离线诊断分别可救 65、63、39 次，加回同一在线门限后为 7、4、3 次。提名实验的当前帧与四帧模型均为同参数 MLP。训练集 28,800 个用户记录只有 66 个失守正例。

**30 AP、15 m/s 的第二组开发结果**

| 闭环策略 | 100 秒全程达标 /20 | 全员达标时隙 /4000 | 所有轨迹平均实交 Mbps | 达标轨迹平均实交 Mbps |
|---|---:|---:|---:|---:|
| 固定 NC | 11 | 3985 | 1205.30 | 1214.41 |
| 固定 CB-L5 | 0 | 3692 | 1311.32 | — |
| 最多双 UE 的因果贪心 | 0 | 3693 | 1310.84 | — |
| 当前帧 MLP 候选修复 | 0 | 3694 | 1310.76 | — |
| 四帧 Transformer 候选修复 | 0 | 3698 | 1310.52 | — |
| 四帧 Transformer 物理分位数修复 | 0 | 3694 | 1310.61 | — |

以场景为单位做 10,000 次配对自举。四帧 Transformer 相对当前帧 MLP 每条轨迹多达标 0.20 个时隙（95% 区间 0.05 至 0.40），平均实交差 −0.24 Mbps（−0.54 至 +0.02）。第一组开发集的相应结果为多 0.35 个时隙和 −0.31 Mbps，两者均为 0/20 条整轨达标，固定 NC 为 13/20。两组结果说明固定 CB-L5 附近的局部干预只改善了少数时隙。可事后修复的物理空间和因果策略可利用的空间有明显差距。

八次信道抽样的因果搜索也遇到同一权衡。在第一组开发集上，以 NC 为起点搜索可将平均实交从 1219.41 提至 1228.04 Mbps，但整轨达标数从 13/20 降至 2/20。以 CB-L5 为起点搜索为 1315.95 Mbps、0/20。这个有限预算的贪心未显示全局最优。

**按速度迁移**。固定 30 AP、冻结 15 m/s 训练所得模型，以下为第一组开发场景的无条件吞吐差。场景跨方法、跨速度配对，区间仅反映该组冻结权重的场景不确定性。

| 速度 m/s | 四帧 Transformer − 当前帧 MLP，Mbps（逐点 95% 区间） | 相对差 |
|---:|---:|---:|
| 0 | −2.39 [−4.64, −0.70] | −0.117% |
| 5 | −0.64 [−0.88, −0.40] | −0.037% |
| 15 | −0.31 [−0.67, +0.06] | −0.024% |
| 30 | +1.40 [+0.76, +2.07] | +0.154% |

配对线性斜率为 +0.111 Mbps/(m/s)，区间 [+0.063,+0.168]。相邻差为 +1.75、+0.33、+1.71 Mbps，三组比较同时覆盖 95% 的 Bonferroni 区间分别为 [−0.14,+4.57]、[−0.16,+0.78]、[+0.88,+2.61]。30 m/s 时六种方法均为 0/20 条整轨可行。这些数据不能检验同速训练的 MAPPO 假设。两个开发面板已经用于分析，正式盲测继续保留。

## MAPPO 接口与后续条件

新的共享 Actor 可让全部 30 个 UE 从九动作分布直接采样，复用现有 PPO、GAE、中心 Critic 和 rollout buffer。训练时逐步核对采样 log probability、实际执行动作与 buffer；所有方法以实际交付度量约束。工程代理奖励在可行时为 SR/(1000+SR)，失守时为 −1−z/(1+z)，z 为最坏相对缺口。这种逐时隙代理无法保证整轨满足约束。仅以种子 551337 对 Transformer 做了一次 200 步更新，6,000 个 UE 动作与记录一致、AP 承载超限为零。该结果只验证训练链路。

扩展到 10k/20k 步之前，要求历史信息在独立开发场景上切实提高对可救事件的识别和修复，并改善闭环整轨可行性。本轮没有通过该条件。已有结果不支持宣称 Transformer MAPPO 在本约束下优于 MLP 或固定策略。

## 复现

以下命令从仓库根目录的空实验输出开始，输出在 `analysis_outputs/qos_candidates`。已有档案的旧版闭环缓存没有签名；若要对已有目录做完整独立复播，给闭环命令添加新的 `--run-id`，输出到独立子目录。收集和拟合命令会写入指定实验目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/collect_qos_candidates.py --workers 6
& $py scripts/fit_qos_candidates.py
& $py scripts/fit_qos_physics.py
& $py scripts/fit_qos_physics.py --transformer
& $py scripts/eval_qos_candidates.py --split train --calibrate-greedy --methods NC CB_L2 CB_L3 CB_L4 CB_L5 JT_L2 JT_L3 JT_L4 JT_L5 --workers 6
& $py scripts/eval_qos_candidates.py --aps 10 20 30 40 50 --workers 6
& $py scripts/eval_qos_candidates.py --methods physics_current physics_history physics_transformer physics_current_calibrated physics_history_calibrated
& $py scripts/eval_qos_candidates.py --start-seed 514000 --count 20 --methods NC CB_L5 greedy_pair current_mlp history_transformer physics_current physics_history physics_transformer --workers 6
& $py scripts/diagnose_qos_repair.py
& $py scripts/eval_qos_focus.py
& $py scripts/eval_qos_sampled_search.py --anchor CB_L5 --device cuda
& $py scripts/eval_qos_sampled_search.py --anchor train --device cuda
& $py scripts/plot_qos_transfer_sweeps.py --output analysis_outputs/qos_candidates/transfer_sweeps_verified --workers 6 --check-cache
& $py scripts/report_qos_candidate_gate.py --sweep-dir analysis_outputs/qos_candidates/transfer_sweeps_verified
& $py scripts/train_qos_mappo.py --backbone transformer --steps 200 --seed 551337 --out analysis_outputs/qos_candidates/engineering/reproduce_transformer
& $py -m unittest discover -s tests -v
```

两张图及逐点、逐场数据在 `transfer_sweeps_verified`，同目录的 `speed_contrasts.json` 包含速度差及区间。960 条独立复播轨迹的 576 万个 UE 动作、交付速率、最小裕量和前传超额与旧归档逐项一致。旧版 15 m/s 固定 NC 的 100 条原始轨迹按相对 CB-L5 的差异计编辑数，新版依固定策略的实际在线编辑计为零。闭环逐场结果、配对区间与原始动作在 `closed_loop`。单步物理标签核验和前传诊断在 `collection_audit.json`，目标提名在 `focus`，实际执行动作和逐时隙工程记录在冒烟输出目录。源码摘要在实验目录的 `source_sha256.json`。
