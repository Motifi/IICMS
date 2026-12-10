# 移动场景的逐用户硬 QoS 协议

每条轨迹含 200 个连续的 0.5 秒决策时隙。令 $r_{kt}$ 为时隙 $t$ 中用户 $k$ 的实际交付速率（Mbps），$S_{kmt}$ 表示 AP $m$ 向该用户发送数据。目标是最大化 100 秒内的系统平均交付速率

$$
\max_\pi\quad \frac{1}{200}\sum_{t=1}^{200}\sum_k r_{kt},
\qquad
r_{kt}\ge q_k\quad(\forall k,t),
\qquad
\sum_k S_{kmt}r_{kt}\le C_m/\xi\quad(\forall m,t).
$$

JT 在每个服务 AP 上各计一份前传，在系统交付中每个 UE 只计一次。每个时隙检查全部用户与全部 AP。可行轨迹要求 200 步全部通过。每种策略均报告全员达标时隙数、整轨可行数和包含全部时隙的实际平均 Sum Rate。存在违约的轨迹，其 Sum Rate 仅供描述。逐时隙指标不参与独立样本计数。

## 开发场景

可运行的配置见 [configs/paper_mobile_hard_qos.json](configs/paper_mobile_hard_qos.json)。每个 AP 的容量从 150–300 Mbps 均匀抽取，每个 UE 的保底速率从 0.1–0.5 Mbps 均匀抽取，两者在单条轨迹内固定。保留 30 AP、30 UE、4 天线/AP、20 MHz、0.2 W/AP、前传系数 1 和共享快层。静止 CSI 年龄为零，移动时为 1 ms。论文取值 50–200 Mbps 和 2–20 Mbps 作为对照。旧图保留原参数及原结算器。这里的前传分析针对论文式下行数据承载。

环境依次计算空口速率、AP 请求负载、比例限速和实际交付。任一 AP 请求负载超过容量即记一次前传限速时隙。另记超预算请求占全部 AP×时隙的比例，以及同动作限速前后的实际 Mbps 差。两者都可在平均利用率较低时揭示局部拥塞。对固定动作与信道，存在满足速率下限的分配，当且仅当每个 UE 的空口速率均达到其下限且每个 AP 承载的保底速率总和不超过其容量。此检查可以区分空口不足、前传不足和等比例分配损失。

## 复现

在项目根目录执行。旧面板须有本地归档的模型权重和评估目录。因果搜索基线回放使用 CUDA 和原始预算。学习策略回放、固定策略回放、开发校准均不更新权重。

```powershell
.\.venv\Scripts\python.exe scripts/audit_qos_learned.py
.\.venv\Scripts\python.exe scripts/audit_qos_learned.py --verify
.\.venv\Scripts\python.exe scripts/audit_qos_baselines.py fixed --jobs 4
.\.venv\Scripts\python.exe scripts/audit_qos_baselines.py planner
.\.venv\Scripts\python.exe scripts/report_hard_qos.py
.\.venv\Scripts\python.exe scripts/calibrate_hard_qos.py
.\.venv\Scripts\python.exe scripts/calibrate_hard_qos.py --verify-config configs/paper_mobile_hard_qos.json
.\.venv\Scripts\python.exe scripts/calibrate_hard_qos.py --locked-validation
.\.venv\Scripts\python.exe scripts/evaluate_frozen_hard_qos.py --workers 8
```

完整回放统计写入 `analysis_outputs/hard_qos/combined.csv` 与 `combined.md`。学习方法按训练种子与场景留存结果，固定与搜索方法按场景留存结果；不同训练种子复用相同场景。开发校准的菜单含九种固定动作和两种读取已到达报告的规则。逐步查看真实结果后再从菜单挑选可行动作，仅用于测量这个有限菜单的事后可行空间。新参数的正式训练需使用能读到用户需求、并以逐时隙约束评估和选模的策略。

上述无参数校准命令适用于首次从头生成开发结果。已有校准缓存时使用 `--report-only` 重建报告。已锁定的额外开发验证使用场景 318450–318469，并复用同一容量分位数，对比 50–200、150–300 和 350–650 Mbps；用户需求分位数、无线信道和每档速度的因果参考策略保持一致。其结果见 `analysis_outputs/hard_qos/calibration/locked_validation_summary.json`。

最后一条命令把同一批冻结检查点迁移到新配置，仅在已登记的 20 个开发场景上推理；输出在 `analysis_outputs/hard_qos/frozen_transfer/`。该组与原参数回放分别报告。
