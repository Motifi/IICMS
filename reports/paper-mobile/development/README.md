# Development measurements on 100-second mobile trajectories

These four tables use scenes 90500–90507 for development. The radio equations, parameter choices and stream sensitivity are described in [PAPER_ALIGNMENT.md](../../../PAPER_ALIGNMENT.md). Learning settings, comparator definitions and the history intervention are in [PAPER_TRANSFORMER_STUDY.md](../../../PAPER_TRANSFORMER_STUDY.md).

| File | Unit of observation | Interpretation |
|---|---|---|
| [history-intervention.csv](history-intervention.csv) | One trained actor and one scenario | At deployment, repeat the current report into all four frame slots. Compare action distributions, deterministic decisions and resulting throughput with full history. |
| [csi-age-intervention.csv](csi-age-intervention.csv) | One trained actor and one scenario | Offline diagnostic. Give the common fast-layer precoder instantaneous CSI on the same trajectory, preserving policy weights and all other simulation settings. |
| [stream-admission.csv](stream-admission.csv) | One fixed policy and one scenario | Jointly reserve service at all transmitting APs and enforce four streams per AP per block. Recompute feasible rates and the precoder. |
| [unilateral-probes.csv](unilateral-probes.csv) | One sampled UE and slot | Hold peer actions fixed and score nine choices with the same realized channel. This measures one-step offline headroom for that UE. |

For the two training seeds 137 and 251, giving the fast layer ideal CSI increases the Transformer's advantage over the paper-reference MAPPO by 0.00, 34.11, 173.34 and 67.80 Mbps at 0, 5, 15 and 30 m/s. Both comparison policies kept their previously trained weights. Even with ideal CSI, the development advantage is largest at rest. The primary study uses the causal fast layer.

The paired unilateral probes around the calibrated fixed action give mean oracle improvements of 7.50, 5.66, 8.65 and 6.42 Mbps at the same speeds. Each value averages ten probes per scene over eight scenes. Users' precoders, interference and AP transport interact, so adding these single-user gains cannot establish a system upper bound.
