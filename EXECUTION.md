# CPU 与 GPU 执行方式

论文对照把 30 个 UE 放在同一批次运算。每个 UE 仍有各自的策略参数、价值函数、训练样本排列、梯度裁剪、Adam 状态和 ValueNorm 统计量。集中式 Critic 的输入可由一个场景下的所有 UE 共用。批量采样会改变随机数的消费顺序。跨版本比较策略性能时，两种方法都需要在同一源码版本重新训练。

| 计算 | 当前实现 | 设备选择的依据 |
|---|---|---|
| 拓扑、轨迹、码本、信道抽样、已到达报告、动作解码 | CPU 和 NumPy | 不同无线后端重放同一场景和随机流 |
| 论文无线计算 | NumPy 或 Torch CPU/CUDA | 将多个环境的 SLNR 求解、波束功率、干扰、Shannon 映射和前传容量投影合批。以复数双精度与 NumPy 参考对照 |
| 旧 physical/legacy、前传事件队列与因果贪心 | CPU | 这些入口使用逐事件更新、稀疏调度和可变簇，CPU 子进程可并行推进不同场景 |
| Actor/Critic 推理、PPO 反向传播、Adam | Torch CPU/CUDA | 论文版按 UE 批处理独立参数；共享策略按环境和 UE 合批。历史模型和循环策略保留原有路径 |
| 回放收集、回报和 GAE | CPU | 环境按步产出 NumPy 数据，归一化只需冻结矩。前馈 PPO 可将一轮样本放入显存，跨多个 epoch 使用；显存不足时按 minibatch 传输 |
| 评估、选模、保存 | 推理跟随设备；指标、配对统计、绘图、检查点和日志由 CPU 处理 | 评估可单独指定设备；仅改变推理设备时，可核对初始场景指纹 |

## 使用入口

`train_main.py --device auto|cpu|cuda` 控制策略和 PPO。显式指定 CUDA 时会检查可用性。旧命令中单独的 `--cuda` 仍表示强制 CPU。`--paper_radio_device numpy|cpu|cuda` 单独控制论文无线计算，默认 NumPy。同一 CUDA 无线进程可批处理多个环境，使用 `--vec_env dummy`。CPU 无线与 GPU 策略可以搭配 CPU 环境子进程。`--paper_update_backend serial` 可用逐 UE 的 PPO 实现复核批量更新。

`run_paper_mobile.py` 也支持上述两个设备选项，输出目录区分源码摘要、策略设备和无线后端。默认在有 CUDA 时每次执行一个实验单元；CPU 默认三个。`--jobs` 调整同时运行的独立单元数。`evaluate_iicms.py` 与 `select_best_checkpoint.py` 支持用 `--device` 覆盖已保存的推理设备。

## 断点与旧实验

开发驱动在保存间隔和最后一次更新写入 `models/training_state.pt`。同一版本、同一后端重启该开发单元会从最近的完整断点继续。独立策略状态包含每个 UE 的优化器和归一化统计、环境状态、随机数状态、原始奖励和曲线。只保存了模型权重的旧实验可以加载做评估。运行旧面板剩余单元时，应使用当初冻结的代码和协议，以保留配对可比性。

## Windows 本机计时

RTX 5070 Ti，PyTorch 2.9.1+cu130，30 AP、30 UE、移动历史 Actor、2 个环境、每环境 200 步，5 个 PPO epoch、4 个 minibatch。每种组合独立运行 3 次更新，以下为后两次的中位数。吞吐用每轮 400 个环境步除以采样与更新时间之和，范围不含进程启动、磁盘写入与评估。不同设备的吞吐测量不用于比较策略得分。

| 策略/PPO | 论文无线 | 采样秒/轮 | 更新秒/轮 | 环境步/秒 |
|---|---|---:|---:|---:|
| CPU | NumPy | 1.223 | 0.608 | 218 |
| CUDA | NumPy | 1.558 | 0.264 | 220 |
| CUDA | CUDA | 1.764 | 0.252 | 198 |

在提交 `db54868` 上使用相同参数和 CPU 线程设置，旧 CPU 策略加 NumPy 无线为 51.7 环境步/秒，旧 CUDA 策略加 NumPy 无线为 20.1 环境步/秒。按各自同设备组合对照，重构后约为旧版的 4.2 倍和 10.9 倍。上述结果只覆盖单个训练单元，整张多种子面板的墙钟时间还取决于并发数、验证和落盘。

单测无线环境时，8 个环境合批的 CUDA 吞吐为 702 环境步/秒，NumPy 为 514。单环境分别为 310 和 524。这两组结果解释了为什么论文驱动在两个环境时默认用 NumPy 无线，以及更大批次为什么值得实测 GPU 无线。短计时有硬件与负载依赖。

以下命令仅做工程验收。每条计时命令执行三个更新，结果保存在 `analysis_outputs/execution_audit`。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe scripts/benchmark_paper_execution.py --device cpu --radio numpy --horizon 200
.\.venv\Scripts\python.exe scripts/benchmark_paper_execution.py --device cuda --radio numpy --horizon 200
.\.venv\Scripts\python.exe scripts/benchmark_paper_execution.py --device cuda --radio cuda --horizon 200
.\.venv\Scripts\python.exe audit_training_resume.py --gpu --workers 1 2 --out analysis_outputs/execution_audit/gpu_resume.json
```
