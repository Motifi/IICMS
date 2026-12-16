# 有限前传和信道老化下的动态 AP–UE 关联基线

## 优化问题

每 100 ms，控制器根据已到达的大尺度增益报告选择二值矩阵
\(X_t\in\{0,1\}^{K\times M}\)。第 \(k\) 行的非零列就是用户 \(k\) 的服务 AP。
每行至少一个站，可以跳过最强站，候选范围为所有 AP。簇大小是行和。
不再选择 JT、CB、NC。全程相干 JT，单站也是相同 SLNR 预编码在单个站上的特例，
只使用本站的 CSI。波束、等功率分配、导频和流准入在各基线间固定。

目标为最大化观测期内的系统有效吞吐量
\(T^{-1}\sum_{k,n} b_{kn}\)，其中每个实际交付的比特只计一次。
每个 JT 成员均消耗一份前传数据，发送受所有成员就绪数据的共同前缀限制。
请求关联、生效关联与当块实际发射分开处理。每 AP 同时最多发射四条流，
采用轮转优先级，JT 需要一次获得所有成员的流。关联上限是部分基线自身的参数。

调用 `env.env.step_association(X)` 可推进 10 ms。接口校验每行非空和二值性，
在一个决策周期重复提交同一个矩阵十次，AP 身份不会随新报告自动切换。
传入 `initial_singleton_jt=True` 从最强单站 JT 初始化。
训练入口与旧 Gym 动作头保持原有行为。配置里的历史 `cluster_sizes`、
`cluster_action_mode` 和观测的前五个 AP 仅供旧接口使用，关联策略读取完整的已到达增益矩阵。

## 选择了哪些近期工作

| 工作 | 实现与复核 | 迁移到移动下行时的处理 |
|---|---|---|
| AlAlwani 等，[IEEE WCL 2026](https://doi.org/10.1109/LWC.2025.3647585)，[原文算法 1](https://www1.aucegypt.edu/faculty/kseddik/ewExternalFiles/Alwani_WCL_26_ScalableAssocCF-MassiveMIMO.pdf#page=3) | CAPA 用单用户总增益归一化链路，按累计份额选站。拥塞 AP 保留相对贡献最大的用户，按覆盖率从低到高分轮补充。独立复算图 2(b) 的关联数。 | `capa97` 用文中主阈值 0.97，`capa80` 用敏感性分析的 0.80。AP 关联上限随导频数从 5 变为 10。保留固定导频，不把 LCPA 或原文 SE 算入结果。 |
| Lai 等，[IEEE TVT，HybridUA](https://arxiv.org/abs/2412.15475)，[作者实现](https://github.com/PhuLai/hybrid-cell-free/blob/5502ef6c797fda0262c380ccffe20158e7975c7f/algorithms/HybridUA.py) | `hybrid` 先对逻辑 CPU 分组汇总线性增益。遵循作者代码的总体标准差、绝对 z 分数严格大于 0.4 和唯一最大离群组条件，选一组或两组，再取所选组内累计 95% 增益，含边界并列项。 | 用 NumPy 的 k-means++ 初始化和 Lloyd 迭代把 30 个站分为 6 个地理组，种子为 0。原代码默认 200 站、40 组。逻辑组仅辅助选站，实际通信仍走本仓前传。作者代码对照固定分组，未验证其聚类器和端到端 SE。 |
| Xiao 等，[FairDiff，2025 预印本，算法 2](https://arxiv.org/pdf/2503.24081#page=8) | 先在旧集合上重算当前线性增益和，计算 Jain 指数 F。阈值取升序第 max(1, ceil((1−F)K)) 项。新集合必须提高超过 1 dB。当前值低于阈值，或相对上期下降超过 1 dB，才替换。 | `fairdiff-hybrid`、`fairdiff-top2` 分别搭配 HybridUA 和 Top-2，首个窗口使用候选集。原文默认 CUC 候选和 200 ms 周期。这里使用实际信令、重新填充队列及 CSI 等待时间，不另加论文中断常数。 |
| Liu 等，[IEICE 2025，第 3 节，式 (11)–(15)](https://globals.ieice.org/en_transactions/fundamentals/10.1587/transfun.2024EAL2103/_f) | 先锁定每个用户最强且未满的主站，再按绝对增益争取辅站，拥塞时仅允许替换更弱的辅链路。目标覆盖 95%，按优先顺序执行一遍辅站扩展，被替换者不回访。 | 统一业务与用户等级，按最强链路打破优先级平局。`restricted2`、`restricted4` 分别限制每个 AP 最多关联 2、4 名用户。论文仿真随机分配业务与等级，在 40 站 20 用户场景选用上限 7。 |

以上复现针对关联或切换算法。不同论文的地理分布、功率、前传和 KPI 各异，
原文结果不可与下面的 Mbps 相减。除 HybridUA 的截断并列规则外，同等候选按编号升序决定。
FairDiff 的历史集合为上次下发的请求。信令尚未到齐时，它可能与空口已经生效的集合暂时不同。
CAPA 每轮先计算覆盖率，每名待补用户至多补一条空闲链路，直到达标或无法继续。
原始矩阵可能留下空行，静态核查如实统计。仅在移动实验发生空行时，
优先补未满站，否则从仍有其他服务站的用户处让出一条链路。每条轨迹记录修复数。

额外对照为 `top1`、`top2`、`top3` 和 `hybrid-size`。
后者在自己的可用报告上计算 HybridUA 的每行大小，再选相同数目的全网最强站。
报告额外核对两条轨迹中各用户各时刻的大小，若不完全匹配应说明差异。
固定两站的对照是 `fairdiff-top2` 和 `top2`。
`restricted2` 限制每站服务的用户数，单个用户得到的站数可以变化。

## 协议与边界

- [固定开发配置](configs/association.json)使用 8 个独立布局、3/15/30 m/s、
  11 个确定性配置。每条 100 个窗口，合计 10 s。仅用于建立基线，不选择模型或使用盲测。
- [v2 场景和参数依据](ASSOCIATION_SCENARIO.md)给出前传口径、CSI 截止时间和敏感性实验。
  在 [peer 物理参数](configs/peer_csi.json) 上应用 `configs/association.json` 的覆盖项。
  30 个 AP、30 名用户，
  每 AP 4 天线、0.2 W，20 MHz、1.9 GHz，1 km 正方形，随机路点移动。
  10 个固定复用导频，2.5 ms 物理块。主场景每 AP 每方向 200 Mbps，固定 16 Mbit 缓存。
  本轮用最近可用的带噪导频估计，关闭依赖精确散射谱的预测器。
- 多站 JT 在站间共享量化 CSI，使用最近且及时到达的同成员快照。单站不交换。
  预编码假设可得本块活动用户列表及误差方差，没有单列其反馈费用。每个增删成员的站
  计入协调信令，未对保留的成员另收完整成员表费用。重复负载、控制、CSI 与实际交付分开统计。
- 每步检查功率、并发流数、上下行链路服务量、缓存守恒、交付副本与用户实际交付。
  场景摘要覆盖站点、前传、用户位置、增益、衰落系数和随机状态。策略输入只取已到达报告。
  结果表对布局和速度等权。P05 为各轨迹逐用户时间平均速率的第五百分位，再跨场景平均。
  切换率按相邻请求集合不同的用户比例计算。活跃率为用户实际发射的物理块占比。
- 先在同一布局内取三速均差，再以布局为单位做 20,000 次配对重采样。
  95% 区间是未经多重校正的逐项描述。八个布局和短轨迹不足以验证普适优势。

## 复现

从根目录使用 Python 3.11 和仓库依赖。每次运行使用新的输出目录。
若要限制 Windows CPU 亲和性，先按本机拓扑设置启动进程，子进程继承。
本次主机的 6 个性能核对应逻辑处理器 0–11，掩码 4095。其他机器需按实际拓扑确定。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
# 仅限已核对本机性能核掩码时使用
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]4095
python -m scripts.association_reference --output analysis_outputs/jt-association-reference
python -m scripts.association_study --sweep --jobs 10
python -m scripts.association_sensitivity
python -m scripts.association_study --jobs 10
python -m scripts.association_report
python -m unittest discover -s tests -v
```

冒烟运行可另用 `python -m scripts.association_study --smoke --output analysis_outputs/jt-association-quick`。
主实验默认目录为 `analysis_outputs/jt-association-dev-v2`，敏感性实验在同名加 `-sweep` 的目录。
若指定目录，运行及汇总命令都要传入相同的 `--output`。v1 结果需在提交 `0b48bd7` 上复查。
输出包含配置、源文件摘要、决策时增益与时间戳、请求与实际发射、用户速率和链路流量。
汇总脚本先重放关联，再验证场景配对及速率等记录，最后生成 `summary.json` 和 `RESULTS_ZH.md`。

静态 CAPA 采用 [Demir 等的信道设置](https://github.com/emilbjornson/cell-free-book/blob/main/code/generateSetup.m#L60-L161)。
每个阈值复用同一批 1,000 个环面布局，50 站、20 用户、高差 10 m，每站上限 5。
正态近似区间基于独立布局均值。没有对齐 MATLAB 随机流。

单独核对 HybridUA 时，准备[作者仓库指定版本](https://github.com/PhuLai/hybrid-cell-free/tree/5502ef6c797fda0262c380ccffe20158e7975c7f)。
将下方路径换为该版本的本地根目录。脚本校验三份源码 SHA-256，
仅加载关联循环与所需函数，移除导频及结果对象的依赖，在相同合成增益与分组上逐元素比较。
运行移动基线不依赖作者代码。

```powershell
python -m scripts.association_hybrid_check ./hybrid-cell-free --output analysis_outputs/jt-association-hybrid
```
