# Paper-aligned mobile cell-free study

## Frozen sequential decoder

[Independent test report](sequential-confirmation/report.md) · [Six-policy AP figure](sequential-confirmation/sum-rate-vs-aps.pdf) · [Six-policy speed figure](sequential-confirmation/sum-rate-vs-speed-six-policies.pdf) · [Speed figure with causal search](sequential-confirmation/sum-rate-vs-speed.pdf) · [Training budget comparison](development/sequential-budget/report.md)

On five fresh training seeds and twenty independent test scenes, the sequential Transformer beats the paper MAPPO in all 400 paired trajectories. Its gain over the matched sequential MLP is 2.09, 0.71, 0.29 and 3.45 Mbps. The slope interval includes zero. The centralized causal search has the highest mean at every speed. Reconstruct the primary intervals directly from the published scenario CSV with `python scripts/verify_sequential_report.py`.

## Earlier flat-policy confirmation

[AP-count and user-speed figures with six policies](figure-sweeps/README.md)

[Independent test report](confirmation-92f8eaafc694/report.md) · [Sum rate and paired gain](confirmation-92f8eaafc694/sum-rate-and-gain.pdf) · [Training curves](confirmation-92f8eaafc694/training-curves.png) · [Diagnostic scene table](confirmation-92f8eaafc694/diagnostics/scenarios.csv) · [Development measurements](development/README.md)

The Transformer beats the paper-reference MAPPO in all 400 registered seed/scenario pairs. Its absolute advantage decreases with speed. Matching the training objective, observation and model capacity yields equal Transformer and MLP throughput at 15 and 30 m/s. The validation-selected heuristic has the highest sample mean at every speed.

All 20 trained Transformer policies (five seeds at each of four speeds) chose a single mode and size throughout all 20 held-out scenes. Each policy made 120,000 UE decisions. At 0, 5 and 15 m/s every seed chose CB, with cluster size varying across seeds. At 30 m/s every seed chose NC. The identities of APs in a Top-L cluster still follow the time-varying gain ranking. The deployment evidence therefore supports learning a speed-specific default action and provides no evidence of per-UE adaptation in mode or size on the held-out panel.

## Reproducing a registered cell

The frozen run used native Windows, Python 3.11.16, NumPy 1.26.4 and PyTorch 2.9.1+cu130, with CPU policy updates and NumPy radio calculations. The [source archive](confirmation-source.zip) holds the exact 78 source/configuration files recorded in the freeze, including their original line endings. Its SHA-256 is `911885f3aa1a7529449faea72e8a23a7479c0b85f3a2320e70430b902299c2c1`. The reproduction command verifies each source against the published freeze, trains with the locked seed and settings, evaluates the original 20 trajectories and compares each rate with the published result. It requires a new output directory for its copy of the frozen code, logs and models.

```powershell
.\.venv\Scripts\python.exe scripts/replay_frozen_paper_cell.py --actor transformer --speed 30 --seed 101 --output analysis_outputs/replay-101-v30
```

The per-cell training budget is 9,600 environment steps. This experiment uses the paper's power-sum link convention and payload backhaul budgets. The separate four-stream joint-admission sensitivity and comparisons with ideal CSI are available in the development measurements.

An independent native-Windows replay of the 30 m/s Transformer cell with training seed 101 reproduced all 20 stored scene rates exactly, with a mean of 912.882000 Mbps and maximum absolute difference of 0 Mbps.
