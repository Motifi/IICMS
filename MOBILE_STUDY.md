# 本地移动 cell-free 实验

## 当前修复版预算验证

旧版 60 万步队列已暂停。修复版在 Windows 实验工作树中以独立入口运行。复现命令在该工作树根目录执行。

```powershell
$py = 'D:\Projects\IICMS_new\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py audit_mobile_budget.py
```

同一训练轨迹分别在 9600、19200、38400 环境步保存，后两段恢复前一段的完整训练状态。MLP 和时空 Transformer 各用 733、769 两个开发训练种子，在 0、30 m/s 分别训练。统一使用 Actor 学习率 0.0001、8 个 worker、200 步 rollout、5 个 PPO epoch 和 100 个 minibatch。每个检查点确定性评估 91000–91019 的 20 条连续 100 秒轨迹。这个预算审计不打开盲测，也不触发正式训练。

每次预算倍增后，gain_over_previous.json 给出同一训练种子内的配对场景差。全部完成后，paired_comparisons.json 用 38400 步作为参照，给出绝对差、相对差及二十个场景的配对 bootstrap 区间。若某短预算在每个速度、Actor 和训练种子上的相对差 95% 下界均达到 −1%，该预算通过本次开发阶段的实用判据。该区间只描述场景不确定性。运行进度位于 `analysis_outputs/mobile-budget-audit/status.json`。

修复版使用对称 Huber 损失，并在 CUDA 断点中保存 ValueNorm 均值、二阶矩和去偏系数。旧版 CUDA 断点缺失这些统计量，只能用于权重诊断。GPU 完整恢复可用 `audit_training_resume.py --gpu --workers 2 --out analysis_outputs/resume-audit/gpu.json` 核验。

## 原正式队列的协议与复现


工作基线为 `codex/mobile-physical-iicms` 的 `9c5681a`。使用 Windows 本机的 Python 环境，从 `D:\Projects\IICMS_new\project1` 执行。完整参数和种子见 [mobile_protocol.json](mobile_protocol.json)，物理假设和基线见 [RADIO_PROTOCOL.md](RADIO_PROTOCOL.md) 和 [BASELINES.md](BASELINES.md)。

```powershell
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py run_local_mobility.py
```

该入口有进程锁。已在后台运行时，通过以下命令查看进度。

```powershell
Get-Content analysis_outputs/mobile-delivered-rate-v1/status.json
Get-Content analysis_outputs/mobile-delivered-rate-v1/progress.jsonl -Tail 5
Get-Content analysis_outputs/mobile-delivered-rate-v1/local.stderr.log -Tail 12
```

## 测量和随机化

- 一个场景从一次 reset 开始，随后连续运行 200 个 0.5 秒决策。主指标为唯一交付的 UE 数据比特总量除以 100 秒，再换算为 Mbps。JT 的每份 AP 副本都消耗前传。20 MHz 将系统频谱效率与系统速率联系起来，因此在同一面板上按系统频谱效率选模与按系统速率选模排序相同。
- 每个速度单独训练、校准和评估。训练与调参训练种子分开。每个并行环境的种子为主种子加 1000 乘以 worker 序号，架构之间共用。训练拓扑每集重采样。选模用 91000–91019，调参与 RSSI 校准用 92000–92019。历史面板 93000–93019 已退役。代码、学习率和阈值一起冻结到 freeze.json 后才允许主入口使用 103000–103019。
- 两个主 Actor 使用相同的四帧观测、flat 九动作、MLP Critic、team_rate 奖励和 PPO 工作量。MLP 和时空 Transformer 各比较两个 Actor 学习率，用独立训练种子 719 各跑 3200 步，在调参面板比较 100 秒平均交付率。相同分数时选较大学习率。消融继承相应主架构的学习率。正式配置每个种子 600000 环境步，8 workers × 200 步，每次更新 5 个 PPO epoch。调参训练只有两次 rollout 更新，其结果只解释为短预算下的选择。
- 主 Transformer 按固定 AP 坐标对齐历史，编码 self UE、邻居 UE、AP 和帧时间。两种 Actor 都可以读取已到达报告中的位置、队列、CSI 年龄和报告年龄。旧 Transformer 保留原读出。当前帧消融在 Actor 内截取数据，Critic 仍读取四帧。近似等容量 MLP 的前向有效参数为 115299，与时空 Transformer 的 115594 相差 0.26%。
- 单场工程验收用两步训练、200 步选模和 200 步独立评估。已有 checkpoint 不参与调参或正式训练。正式结果按训练种子和场景配对，使用同一套两维重采样权重跨方法和速度计算差值。相对差的分母为该速度 MLP 的平均速率。整体趋势取 Δ 对实际速度的线性斜率，三个相邻增量使用同时区间，静止档对全部基线作同时比较。

## 分项复现

```powershell
& $py -m unittest discover -s tests -v
& $py audit_radio_sensitivity.py --steps 200 --out analysis_outputs/radio-sensitivity/paired-100s.json
& $py audit_training_resume.py --out analysis_outputs/resume-audit/windows-cpu.json
& $py run_mobile_study.py accept --actor transformer --speed 15
& $py run_registered_baselines.py calibrate --speed 0
& $py run_mobile_study.py tune --actor mlp --speed 0 --lr 0.0001
```

完整队列在四档、两个主 Actor 全部通过工程验收并核对本机多进程结果后执行等预算调参，然后检查四档 RSSI 校准和训练源码摘要，冻结参数，依次执行五个种子的正式训练与评估、盲测基线及统计分析。各个子命令的实参写入单元日志首行。训练曲线含 rollout 与 PPO 更新时间，选模文件含选模耗时。每个 evaluator JSON 的 scenarios 保留逐场景交付率、动作计数、决策耗时、前传与 CSI 年龄。训练、选模、测试数据分开留存。

终止后可用同一入口恢复，已完成的单元按源码摘要复用。未完成的训练从最近一次完整保存的 PPO 更新边界恢复到新 run，包含 Adam、归一化、缓存、仿真状态、随机数和原始奖励。单元内中断的确定性选模和评估可以重算。系统重启后需重新启动入口。

最终统计位于 `analysis_outputs/mobile-delivered-rate-v1/report/`。在盲测数据完整之前，不以工程速率、调参速率或单条轨迹判定研究假设。
