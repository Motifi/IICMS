# Development measurements on 100-second mobile trajectories

These tables use scenes 90500–90507 for development. The radio equations, parameter choices and stream sensitivity are described in [PAPER_ALIGNMENT.md](../../../PAPER_ALIGNMENT.md). Learning settings, comparator definitions and the history intervention are in [PAPER_TRANSFORMER_STUDY.md](../../../PAPER_TRANSFORMER_STUDY.md).

| File | Unit of observation | Interpretation |
|---|---|---|
| [history-intervention.csv](history-intervention.csv) | One trained actor and one scenario | At deployment, repeat the current report into all four frame slots. Compare action distributions, deterministic decisions and resulting throughput with full history. |
| [csi-age-intervention.csv](csi-age-intervention.csv) | One trained actor and one scenario | Offline diagnostic. Give the common fast-layer precoder instantaneous CSI on the same trajectory, preserving policy weights and all other simulation settings. |
| [stream-admission.csv](stream-admission.csv) | One fixed policy and one scenario | Jointly reserve service at all transmitting APs and enforce four streams per AP per block. Recompute feasible rates and the precoder. |
| [unilateral-probes.csv](unilateral-probes.csv) | One sampled UE and slot | Hold peer actions fixed and score nine choices with the same realized channel. This measures one-step offline headroom for that UE. |
| [primary-capacity.csv](primary-capacity.csv) | One scenario and speed | For every slot, sum the payload capacities of distinct primary APs. Every legal action charges at least one copy to its primary AP, giving an optimistic transport upper bound. |
| [motion-supervision.csv](motion-supervision.csv) | One trained actor and scenario | History intervention and next-distance forecast error after adding motion supervision to PPO. |
| [action-sampling.csv](action-sampling.csv) | One trained actor, temperature and scenario | Compare deterministic decisions with temperature-scaled sampling. The action RNG is independent of the environment, with common Gumbel noise across policies and temperatures. |
| [joint-hindsight.csv](joint-hindsight.csv) | One sampled slot | Centralized offline coordinate search with the actual channel visible for scoring and the common aged precoder for transmission. |

For the two training seeds 137 and 251, giving the fast layer ideal CSI increases the Transformer's advantage over the paper-reference MAPPO by 0.00, 34.11, 173.34 and 67.80 Mbps at 0, 5, 15 and 30 m/s. Both comparison policies kept their previously trained weights. Even with ideal CSI, the development advantage is largest at rest. The primary study uses the causal fast layer.

The paired unilateral probes around the calibrated fixed action give mean oracle improvements of 7.50, 5.66, 8.65 and 6.42 Mbps at the same speeds. Each value averages ten probes per scene over eight scenes. Users' precoders, interference and AP transport interact, so adding these single-user gains cannot establish a system upper bound.

The [causal channel-search probes](causal-search.csv) choose the profile before the simulator draws the actual channel. A central policy uses the arrived large-scale gain, reported squared channel correlation, configured AP budgets and eight independent synthetic channel pairs. One coordinate round over the nine legal decisions gains 48.68, 28.49, 46.26 and 35.02 Mbps relative to the four anchors on the sampled slots. Each cell uses eight scenes and five probes per scene. Inference used approximately 0.35–0.79 s per action profile on this machine, including the independent numerical cross-check. These measurements motivate a training-only teacher that can be discarded at deployment.

The upper bound from occupied primary APs is 2,358.80, 2,052.86, 2,042.97 and 2,047.80 Mbps. For comparison, at 30 m/s a new policy would need to exceed 1,206.34 Mbps to beat the observed stationary advantage of 613.08 Mbps over the paper reference, given the same 30 m/s reference rate of 593.26 Mbps. The transport bound alone leaves that possibility open. Realizing the rate also depends on interference, power allocation and additional JT copies.

Two rounds of centralized hindsight search on five predetermined slots in each development scene found joint profiles gaining 131.35, 135.31, 211.01 and 209.81 Mbps over their respective fixed anchors. The search tests all nine actions for each UE while fixing the others. It produces feasible profiles with privileged information and does not establish a global optimum. The sampled-slot gains use different averaging from a full 100-second deployment.

In a separate full-trajectory deployment of the four-frame Transformer, sampling at the training temperature of 1 reduced delivered Mbps relative to argmax by 14.03, 32.15, 37.85 and 25.46 across the four speeds. At temperature 0.35 the changes were −0.47, −5.25, −8.46 and +0.14 Mbps. A single fixed action-randomness stream per scenario limits inference about sampling variance.

The shared Transformer trained with five-UE paired simulator credit changed delivered Mbps by +18.10, +7.08, −13.52 and 0.00 versus ordinary PPO at equal training radio-call budget. At equal policy steps the corresponding changes were +10.51, +7.08, −3.91 and 0.00. Files prefixed `paired-credit-` provide paired scene rates for both architectures and resource controls. The new credit signal improved static performance in this development panel, without improving high-speed throughput.

The [budget comparison](budget-9600-19200.json) resumes four-frame peer-baseline checkpoints with their optimizer and RNG state. Increasing the budget from 9,600 to 19,200 steps raised both backbones' mean development throughput by about 0.20 Mbps at 15 m/s and changed neither mean at 30 m/s. The [architecture ablation](matched-architecture-gain.csv) compares one and four frames with and without the peer-action baseline.

The [device measurements](device-timing.csv) separate rollout and optimizer wall time for the same two-worker, 400-step updates. On the RTX 5070 Ti, placing the Transformer policy on CUDA increased measured throughput from 54.5 to 87.7 environment steps/s with NumPy radio. Placing the radio calculations on CUDA as well yielded 89.4 steps/s. The frozen confirmation used CPU policy and NumPy radio throughout.
