# AP 数量与 100 秒平均系统交付速率

[矢量图](sum-rate-vs-aps.pdf) · [均值与逐档 95% 区间](sum-rate-vs-aps-points.csv) · [配对增益](ap-sweep-paired-gains.csv) · [逐轨迹数据](ap-sweep-scenes.csv)

使用在 30 AP、15 m/s 上训练的三种策略，冻结权重后回放 10、20、30、40、50 AP。保持 30 UE、每 AP 四天线、20 MHz 和 15 m/s。三个学习策略各有五个训练种子，每个 AP 数量使用相同的八个开发场景 90500–90507。每条轨迹 200 步、100 秒，JT 载荷计一次。固定 CB-L5、JT-L2 和 NC 从同一 AP 扫描的原始记录读取，每个 AP 数量与场景的初始无线状态摘要均已核对。全表共 600 条学习策略轨迹与 120 条固定策略轨迹。

| AP 数量 | 顺序 Transformer | 顺序 MLP | 论文 MAPPO | 固定 CB-L5 | 固定 JT-L2 | 固定 NC |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 554.98 | 554.15 | 365.40 | 558.06 | 342.92 | 485.99 |
| 20 | 911.92 | 910.59 | 623.24 | 912.92 | 603.58 | 838.38 |
| 30 | 1127.70 | 1126.80 | 814.52 | 1127.69 | 795.54 | 1073.55 |
| 40 | 1336.47 | 1336.52 | 1003.41 | 1336.00 | 997.09 | 1273.22 |
| 50 | 1466.74 | 1467.33 | 1123.11 | 1466.32 | 1104.75 | 1413.15 |

单位为 Mbps。Transformer 在五档均超过论文 MAPPO。相对同样使用顺序解码的 MLP，Transformer 在 10、20 AP 的逐档配对区间下界高于零，在 30、40、50 AP 的区间覆盖零。三种固定策略中 CB-L5 的五档均值最高，Transformer 与它的差值介于 −3.08 和 +0.47 Mbps。区间对训练种子和场景配对重抽样，未对五档 AP 比较做多重校正。

[相同六种策略的速度图](sum-rate-vs-speed-six-policies.pdf)采用独立测试场景 107500–107519，两张图的 30 AP、15 m/s 交点来自不同场景面板。[速度图的均值及逐档区间](sum-rate-vs-speed-six-policies-points.csv) · [固定策略的 240 条速度轨迹](speed-fixed-scenes.csv)。

```powershell
python scripts/plot_sequential_ap_sweep.py --jobs 3
python scripts/plot_sequential_speed_sweep.py --jobs 3
```
