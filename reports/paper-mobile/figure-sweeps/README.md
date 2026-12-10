# 100 秒实际交付 Sum Rate

两图使用论文口径的公共无线模型，每条轨迹由 200 个连续决策步组成。每个 UE 的 JT 载荷只计一次。

| 图 | 横轴 | 固定条件 | 评估面板 |
|---|---|---|---|
| [AP 数量](sum-rate-vs-aps-five-seeds.pdf) | 10、20、30、40、50 AP | 15 m/s、30 UE，沿用在 30 AP 上训练的权重 | 5 个训练种子 × 8 个开发场景 |
| [用户速度](sum-rate-vs-speed.pdf) | 0、5、15、30 m/s | 30 AP、30 UE，各速度单独训练 | 5 个训练种子 × 20 个独立测试场景 |

两图的 30 AP、15 m/s 交点来自不同场景面板。固定策略在每条场景轨迹上执行一次。区间按完整训练种子和完整场景重抽样，固定策略仅随场景变化。

## AP 数量的配对结果

每档 AP 数量下，Transformer 和匹配 MLP 在全部 40 个训练种子与场景组合中交付率相同。下表为 Transformer 相对固定 CB-L5 的差值。区间为各档逐项 95% 区间。

| AP 数量 | 差值（Mbps） | 配对 95% 区间（Mbps） |
|---:|---:|---:|
| 10 | −22.69 | [−35.51, −10.14] |
| 20 | −28.63 | [−40.51, −17.49] |
| 30 | −14.66 | [−19.74, −9.27] |
| 40 | +0.96 | [−6.00, +9.58] |
| 50 | +12.74 | [+0.98, +24.92] |

逐点均值和区间见 [AP 图数据](sum-rate-vs-aps-five-seeds-points.csv) 和 [速度图数据](sum-rate-vs-speed-points.csv)。全部 AP 对照的配对差值见 [ap-paired-gains.csv](ap-paired-gains.csv)。速度对照的配对数据与趋势见[独立测试报告](../confirmation-92f8eaafc694/report.md)。

```powershell
python scripts/plot_figure_sweeps.py aps-five-seeds
python scripts/plot_figure_sweeps.py speed
```
