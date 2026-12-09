# Sequential UE mode and cluster-size decoding

Both matched PPO actors use the same radio score estimator, fixed ridge penalty, and random UE order. Each decision begins with all users at the calibrated anchor. The decoder updates AP serving and protection counts after each UE decision. The prefix ablation keeps these counts fixed at the anchor throughout. The actor-free control uses the fitted radio scores alone.

| Speed (m/s) | Transformer (Mbps) | TF minus matched MLP [95% CI] | TF minus fixed-prefix TF | TF minus actor-free decoder | TF minus paper MAPPO |
|---:|---:|---:|---:|---:|---:|
|0|1790.56|+3.03 [1.17, 4.96]|+0.39 [0.03, 0.82]|-3.22 [-4.97, -1.31]|+719.01 [523.27, 905.37]|
|5|1336.22|+1.55 [0.39, 2.90]|+0.03 [-0.19, 0.30]|+0.05 [-0.32, 0.56]|+436.76 [346.29, 533.15]|
|15|1142.14|+0.05 [-0.87, 0.98]|-0.07 [-0.16, 0.01]|+0.17 [-0.18, 0.56]|+355.82 [271.31, 457.48]|
|30|880.28|+2.76 [0.35, 5.72]|+0.45 [-0.75, 1.86]|+1.85 [1.02, 2.54]|+269.66 [243.46, 296.60]|

All differences are in Mbps. The teacher scores were previously generated from independent synthetic channel draws on training scenarios only. Training replay reconstructs the teacher order and AP membership by ID. The first queried training profile at each speed is checked against a fresh GPU search. No teacher query or realized channel is used for deployed decoding. See [paired contrasts](paired.json) and the [actor-free comparison](tf-vs-no-actor.json).
