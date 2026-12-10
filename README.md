# IICMS

移动场景的论文对照使用 `run_paper_mobile.py`。无线模型与论文的逐式对应见 [PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md)。CPU/GPU 分工、本机计时和复现命令见 [EXECUTION.md](EXECUTION.md)。下文同时保留较早物理协议的运行入口。

### 移动场景实验结果

30 AP、30 UE 的新开发实验逐步核对了两种 MAPPO 的联合动作，给出了 Top-L 合作簇的等价判据、逐 AP 前传与最低速率的不可行证书，以及双 UE 搜索的 CPU/CUDA 对照。[实验结果、论文方向与复现命令](NC_SWITCH_STUDY.md)

逐用户硬 QoS 的开发实验按连续 200 步核验前传与实际交付。候选修复、无固定模式的 MAPPO 训练入口、AP 与速度扫描及独立场景结果见 [QOS_CANDIDATES.md](QOS_CANDIDATES.md)。

顺序解码实验比较 NC、CB、JT 及 Top-L 簇规模。每个模型训练 9,600 个环境步，测试使用 5 个独立训练种子、20 个场景和 100 秒连续轨迹。[AP 数量图](reports/paper-mobile/sequential-confirmation/sum-rate-vs-aps.pdf) · [速度图](reports/paper-mobile/sequential-confirmation/sum-rate-vs-speed-six-policies.pdf) · [配对增益](reports/paper-mobile/sequential-confirmation/paired-gains.pdf) · [开发集预算登记](reports/paper-mobile/development/sequential-budget/registration.json)

## 文件说明

| 文件或目录 | 作用 |
|---|---|
| `train_main.py` | 训练入口，创建环境、策略、Runner 和运行目录 |
| `config.py` | 命令行参数及默认值 |
| `run_contention_600k.sh` | 较早的 Linux 60 万步物理模型实验，同一种子训练 MLP 与 TF |
| `run_contention_600k.ps1` | 同一 60 万步物理模型实验的 PowerShell 入口 |
| `resume_contention_600k.sh` | 中断后复用已有 MLP，继续 checkpoint 选择或 TF 训练 |
| `run_iicms_comparison.sh` / `.ps1` | 可配置的完整训练与评价流程 |
| `evaluate_iicms.py` | 评价学习策略及固定动作、RSSI 基线 |
| `evaluate_existing_runs.sh` | 重新评价已有训练目录 |
| `select_best_checkpoint.py` | 使用固定验证种子选择 checkpoint |
| `tune_rssi_thresholds.py` | 在验证集上校准 RSSI 门限 |
| `run_baseline_suite.sh` | 运行完整启发式基线套件 |
| `summarize_baseline_results.py` | 汇总基线评价结果 |
| `evaluate_ap_count_sweep.py` | AP 数量 zero-shot 扩展评价 |
| `evaluate_backhaul_capacity_sweep.py` | 前传容量 zero-shot 扩展评价 |
| `plot_*.py` | 训练曲线、reward 收敛和 per-UE CDF 绘图 |
| `package_project.py` / `.sh` / `.ps1` | 生成源码清单与本地交付包 |
| `package_results.py` | 打包实验结果 |
| `channel.npz` | 默认信道与场景数据 |
| `requirements.txt` | Python 依赖 |
| `figures/` | 固定增益参考模型的历史结果 |
| `AGENTS.md` | 数据流、建模不变量、测试和协作规则 |

## 核心代码

| 路径 | 作用 |
|---|---|
| `envs/env_iicms_mobile.py` | 移动性环境、观测、SINR、速率、回程、队列和 QoS |
| `envs/physical_downlink.py` | 快速收发块、因果 CSI、MRT/SLNR 与下行多用户 SINR |
| `envs/fronthaul.py` | 逐 AP 信令序列化、用户数据队列和 JT 数据去重 |
| `utils/channel_api.py` | 连续三段路径损耗、空间阴影场、复快衰落和场景文件 |
| `envs/env_core.py` | 场景部署与历史固定增益参考 |
| `envs/env_wrappers.py` | Dummy/Subprocess 向量环境 |
| `algorithms/algorithm/r_mappo.py` | GAE 与 PPO 更新 |
| `algorithms/algorithm/r_actor_critic.py` | Actor/Critic 构造 |
| `algorithms/utils/act.py` | 联合动作分布和动作头 |
| `algorithms/utils/mlp.py` | MLP backbone |
| `algorithms/utils/transformer.py` | Transformer backbone |
| `runner/shared/` | 共享策略 MAPPO 训练循环 |
| `runner/separated/` | 独立策略 MAPPO 训练循环 |
| `utils/policy_evaluation.py` | 验证、checkpoint 指标和平台期统计 |
| `utils/shared_buffer.py` | 共享策略经验缓存 |
| `utils/separated_buffer.py` | 独立策略经验缓存 |
| `tests/` | 环境、动作、训练协议、评价和绘图测试 |

## 早期物理模型的建模设置

### 网络与移动性

| 参数 | 设置 |
|---|---|
| 场景 | `IICMSMobility / PureMobility` |
| 区域 | 1 km × 1 km |
| AP / UE | 30 / 30 |
| 每 AP 天线数 | 4 |
| AP 最小间距 | 50 m |
| 载频 / 带宽 | 1.9 GHz / 20 MHz |
| 每 AP 发射功率 | 0.2 W |
| 移动模型 | Random Waypoint |
| UE 速度 | 15 m/s |
| 决策时隙 | 0.5 s |
| 阴影衰落 | 独立于路径损耗生成的空间相关阴影场 |
| 快尺度 | 默认 5 ms 无线块，0.5 s 更新一次簇和模式 |
| CSI | 默认使用有限、可复用的 TDD 导频和带时间戳的 CSI，支持过期或预测预编码 |

### 动作空间

| 模式 | 含义 | 候选簇大小 |
|---|---|---|
| JT | 服务 AP 复制用户数据，共享 CSI 后做联合 SLNR | 2、3、4、5 |
| CB | 只有主 AP 发送该 UE 的数据，簇内同频 AP 用本地 CSI 调整单 AP 流的波束以抑制向该 UE 的泄漏 | 2、3、4、5 |
| NC | 单 AP 服务，UE 无跨 AP 保护请求 | 1 |

按已送达的大尺度增益报告选 Top-`L`，主实验共有 9 个动作。没有跨 AP 保护任务的单 AP 流采用 MRT。NC 用户的服务 AP 可以响应其他用户的 CB 请求，实际波束决定它的信号和对所有 UE 的干扰。

主实验的 JT 对同一路数据流做复振幅合并，默认加入每 AP 每无线块 5° 标准差的相位残差。`--jt_combining power` 可使用 WCL 式 (5) 的功率相加口径。`--radio_model legacy` 运行历史固定增益模型，缺少 `radio_model` 的旧 checkpoint 配置也按历史模型加载。

### 回程、前传与奖励

| 参数 | 设置 |
|---|---|
| 每 AP 前传容量 | 上下行各按同一随机容量 550–650 Mbps 独立记账 |
| 默认时延和信令 | 单程 0.25 ms，处理 0.15 ms，每条簇变更命令 64 字节，每 AP 每决策步 128 字节遥测 |
| JT 数据和 CSI | 每个服务 AP 传相同数据流；CSI 按实际发出的 complex64 系数记录上下行字节 |
| 前传队列 | 每 UE/AP 流体队列与 AP 数据缓存合计容量为 0.5 s × 服务速率 |
| 到达与交付 | 数据按传输截止时间可用，JT 的相同数据只交付一次。切簇时仍在服务集合内的 AP 保留缓存，CPU 向新 AP 补发待交付数据 |
| 奖励 | `team_rate`，系统交付总速率 |
| 单位 | Mbps |
| QoS 惩罚权重 | 0 |
| QoS 最低速率要求 | 40 Mbps |
| 折扣因子 / GAE λ | 0.99 / 0.95 |

主实验采用每 UE 200 Mbps 的设定输入流量。QoS 与 P05 用于评价。观测使用已经送达的遥测，训练环境每回合重新生成拓扑，评价使用独立场景种子。结果包含空口速率、交付速率、前传数据与信令分项、实际 CB 保护率和发射所用 CSI 年龄。队列积压除以服务速率给出排空时间估计。

默认前传参数是可配置的模拟假设。快衰落采用离散 Doppler 谱，数据块以内的速率用代表发射时刻计算。模型假设接收端可估计等效信道，交付量以该块的可达比特数为限。

### 策略

| 参数 | MLP | TF |
|---|---:|---:|
| 策略共享 | 是 | 是 |
| Actor | MLP | Transformer |
| Critic | MLP | MLP |
| Actor 学习率 | `1e-4` | `1e-4` |
| Critic 学习率 | `1e-4` | `1e-4` |
| 熵系数 | `0.005` | `0.005` |
| Actor hidden | 128 | 128 |
| 动作头 | 9 类平坦分类 | 9 类平坦分类 |
| Critic hidden | 128 | 128 |
| Transformer d_model | — | 64 |
| Attention heads / layers | — | 4 / 2 |
| FFN multiplier | — | 4 |
| Dropout | — | 0 |
| Pooling | — | mean |

共同训练设置：

| 参数 | 设置 |
|---|---:|
| PPO epochs | 5 |
| Mini-batch 数 | 1 |
| Clip | 0.2 |
| 并行训练环境 | Linux 16；Windows 默认顺序执行 |
| Episode / rollout 长度 | 100 |
| 训练预算 | 600k 环境步 |
| 训练 seeds | 1–6 |
| 梯度裁剪 | 10 |

## 验证与测试

| 阶段 | 设置 |
|---|---|
| 训练中 validation | 每 25k 环境步 |
| Validation episodes | 20 |
| Validation seeds | 91000–91019 |
| 高门限 validation seeds | 92000–92019 |
| Validation horizon | 100 |
| Plateau window | 5 |
| Plateau tolerance | 每次 100k 步相对增长低于 0.5% |
| Checkpoint 指标 | `system_se` |
| Checkpoint episodes | 20 |
| 最终 test seeds | 93000–93019 |
| 最终 test episodes | 20 |
| 主结果执行方式 | 确定性 argmax |
| 补充结果执行方式 | 随机策略采样 |



## 本地 VS Code 运行

有NVIDIA GPU 时会自动使用 CUDA，没有 GPU 时自动回退到 CPU。

### 1. 获取代码

```bash
git clone https://github.com/xxlpylsd/project1.git
cd project1
```

也可以在 VS Code 中执行 `Git: Clone`，然后打开仓库目录。

### 2. 创建 Python 环境

建议使用 Python 3.9–3.11。Windows PowerShell：

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux、macOS 或 WSL：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

需要 GPU 时，先确认 PyTorch 能识别显卡：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. 运行测试

在仓库根目录执行：

```bash
python -m unittest discover -s tests -v
```

全套测试不要求 GPU，正常情况下应全部通过。

### 4. Windows 短测

Windows 没有 `fork`，程序会自动把向量环境切换为串行 `dummy` 模式。
先运行 800 步 CPU 冒烟测试：

```powershell
.\run_contention_600k.ps1 -Seed 1 -Smoke
```

短测会依次完成一次 MLP 和 TF 的 rollout 与 PPO 更新。GPU 冒烟测试可去掉
CPU 回退：

```powershell
.\run_contention_600k.ps1 -Seed 1 -Smoke -Cpu:$false
```

### 5. Windows 正式训练

同一种子训练 MLP 和 TF：

```powershell
.\run_contention_600k.ps1 -Seed 1 -Steps 600000 -Envs 4
```

只训练其中一个模型：

```powershell
.\run_contention_600k.ps1 -Seed 1 -Steps 600000 -Algos mlp
.\run_contention_600k.ps1 -Seed 1 -Steps 600000 -Algos tf
```

强制使用 CPU：

```powershell
.\run_contention_600k.ps1 -Seed 1 -Steps 600000 -Cpu
```

如果使用其他 Python 环境，可通过 `-Python` 指定解释器：

```powershell
.\run_contention_600k.ps1 -Seed 1 -Python "C:\path\to\python.exe"
```

Windows 的 `dummy` 环境会顺序执行多个 rollout 环境。复信道与前传模拟在 CPU 执行，GPU 用于策略计算。
需要与服务器接近的并行速度时，建议在 VS Code 中连接 WSL。

### 6. Linux、macOS 或 WSL 正式训练

这套 60 万步实验的 shell 脚本接收种子和训练步数。

```bash
bash run_contention_600k.sh 1 600000
```

补齐其他种子：

```bash
for seed in 2 3 4 5 6; do
  bash run_contention_600k.sh "$seed" 600000 || exit 1
done
```

该脚本在 Linux 下默认使用 `subproc` 并行环境。中断后如需复用已完成的 MLP：

```bash
bash resume_contention_600k.sh 1 600000
```

### 7. 单独测试已有模型

训练完成后，默认最佳 checkpoint 位于：

```text
results/IICMSMobility/PureMobility/mappo/<实验名>_s<种子>/runN/models/
```

确定性测试示例：

```bash
python evaluate_iicms.py \
  --run_dir results/IICMSMobility/PureMobility/mappo/rate_physical_iicms_600000_tf_actor_s1/run1 \
  --seed_start 93000 \
  --episodes 20 \
  --horizon 100 \
  --phase test \
  --checkpoint best \
  --out results/manual_eval_tf_s1_deterministic
```

随机执行测试需要在同一命令中加入 `--stochastic`。测试种子必须与
validation/checkpoint 选择种子保持独立。

要比较固定策略，可对同一个运行目录和同一组诊断种子依次使用 `--fixed_action NC`、`CB_L2`、`CB_L5`、`JT_L2` 和 `JT_L5`。`--fronthaul_latency_ms_override`、`--ue_speed_override`、`--csi_aging_override` 和 `--csi_precoder_override` 支持单因素对照。

## 参数与结果位置

查看完整参数：

```bash
python train_main.py --help
python evaluate_iicms.py --help
```

默认结果目录：

```text
results/IICMSMobility/PureMobility/mappo/<实验名>_s<种子>/runN/
```


