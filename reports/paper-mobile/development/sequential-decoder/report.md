# Sequential UE mode and cluster-size decoding

Both matched PPO actors use the same radio score estimator, fixed ridge penalty, and random UE order. Each decision begins with all users at the calibrated anchor. The decoder updates AP serving and protection counts after each UE decision. The prefix ablation keeps these counts fixed at the anchor throughout. The actor-free control uses the fitted radio scores alone.

| Speed (m/s) | Transformer (Mbps) | TF minus matched MLP [95% CI] | TF minus fixed-prefix TF | TF minus actor-free decoder | TF minus paper MAPPO |
|---:|---:|---:|---:|---:|---:|
|0|1622.12|+3.29 [1.28, 5.04]|-0.20 [-0.59, 0.20]|-2.81 [-5.59, -0.74]|+638.63 [490.06, 790.33]|
|5|1340.31|+0.86 [-0.16, 1.65]|-0.16 [-0.37, 0.06]|-0.53 [-1.30, 0.19]|+498.42 [334.19, 682.33]|
|15|1127.57|+0.15 [-0.42, 0.74]|-0.03 [-0.25, 0.15]|-0.19 [-0.57, 0.17]|+340.49 [310.06, 368.78]|
|30|902.64|+3.73 [2.37, 5.60]|+1.16 [-0.03, 2.18]|+1.33 [0.31, 2.48]|+309.38 [293.90, 323.46]|

All differences are in Mbps. The teacher scores were previously generated from independent synthetic channel draws on training scenarios only. Training replay reconstructs the teacher order and AP membership by ID. The first queried training profile at each speed is checked against a fresh GPU search. No teacher query or realized channel is used for deployed decoding. See [paired contrasts](paired.json) and the [actor-free comparison](tf-vs-no-actor.json).
