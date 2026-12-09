# 顺序策略中的反事实 PPO 更新

父模型各训练 9,600 环境步。在固定的无线分数、四帧 Actor 和打分中心上，两种策略分别用相同预算更新 180 个参数。每个训练时隙采样两个 UE，每个 UE 枚举九个动作，后续 UE 按改变后的条件概率重新采样，使用相同随机数。每个模型另用 1,600 环境步和 28,800 次反事实配置评分。只有训练阶段的动作执行后才接触实际信道。

|速度 (m/s)|Transformer 相对训练前 (Mbps)|Transformer 相对同预算 MLP (Mbps)|相对论文 MAPPO (Mbps)|
|---:|---:|---:|---:|
|0|+0.88|+3.53|+639.51|
|5|+0.22|+0.96|+498.64|
|15|+0.08|+0.24|+340.57|
|30|−0.37|+2.36|+309.01|

开发池包含两个训练种子和八个配对场景。30 m/s 下，相对训练前的 95% 区间为 [−0.84, +0.12] Mbps，相对匹配 MLP 为 [+1.10, +3.95] Mbps。额外训练没有带来可确认的高速改进。论文 MAPPO 使用原登记预算，缺少新增反事实训练，方法总成本有差异。完整区间、相邻差和斜率见 [paired.json](paired.json)，[scenes.csv](scenes.csv) 提供逐轨迹速率，[curves.json](curves.json) 提供 16 个模型的训练记录。

```powershell
.\.venv\Scripts\python.exe scripts/train_sequential_credit.py --out analysis_outputs/paper_mobile/sequential_credit_v1
.\.venv\Scripts\python.exe scripts/replay_sequential_credit.py reports/paper-mobile/development/sequential-credit/policies.zip
.\.venv\Scripts\python.exe scripts/replay_sequential_credit.py reports/paper-mobile/development/sequential-credit/policies.zip --initial
```

The trained and initial policies each reproduced all 128 archived trajectories exactly, including the total number of choices that departed from the fixed anchor. The maximum absolute rate difference was zero for both replays. The [failure table](failures.md) identifies the seed and scenario behind each negative difference.
