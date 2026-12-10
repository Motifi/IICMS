# Frozen initial sequential decoder: 9,600 versus 19,200 training steps

Development validation panel 90500-90507, training seeds 137 and 251, speeds 0, 5, 15 and 30 m/s, matched four-frame MLP and Transformer actors. The 19,200-step policy continues the exact 9,600-step optimizer, environment and RNG state; both budgets are decoded by the frozen initial sequential decoder (causal ridge scores, fixed per-speed anchor, greedy conditional choices).

Cells live in `analysis_outputs/paper_mobile/sequential_budget_dev` (`seq_budget_dev_9600` and `seq_budget_dev_19200`); the frozen register is `registration.json` beside this report.

Metric: delivered team Sum Rate over 200 decision slots of 0.5 s (100 s) in Mbps. Each JT payload is counted once (deduplicated). Deterministic execution; no QoS weight.

## track_mlp

| Speed (m/s) | 9,600-step Mbps | 19,200-step Mbps | Change [95% CI] | Per-seed change |
|---:|---:|---:|---:|---:|
|0|1618.84|1608.34|-10.50 [-19.13, -3.25]|-11.93 / -9.07|
|5|1339.45|1339.36|-0.09 [-1.01, +1.11]|-0.35 / +0.17|
|15|1127.42|1123.62|-3.80 [-5.42, -2.11]|-4.89 / -2.71|
|30|898.91|897.19|-1.72 [-4.25, +0.39]|-3.04 / -0.40|

## transformer

| Speed (m/s) | 9,600-step Mbps | 19,200-step Mbps | Change [95% CI] | Per-seed change |
|---:|---:|---:|---:|---:|
|0|1622.12|1619.40|-2.72 [-5.75, -0.75]|-4.00 / -1.44|
|5|1340.31|1339.79|-0.52 [-1.48, +0.56]|-0.51 / -0.52|
|15|1127.57|1127.13|-0.44 [-1.23, +0.26]|-0.16 / -0.72|
|30|902.64|903.07|+0.43 [-0.69, +1.35]|+0.75 / +0.12|

## Checks

- Frozen decoder protocol, budget pair and code are locked: `frozen_sha256=45b964816b31420d4772a4dac07d94326321677c499fa30fd1077d6531448e40`, `code_sha256=140e75ad182f5b915af1fbb402b1fafb37e9c06e589e2ab9e02ae8aa921f49ce`.
- 16 budget pairs: every 9,600-step evaluation and its 19,200-step continuation passed the panel, budget, experiment-name, run-directory and frozen-setting checks; the resumed configuration differs only in `experiment_name`, `num_env_steps` and `resume_training_state`.
- Every 19,200-step run restored `models/training_state.pt` from the matching 9,600-step run; the logged training-curve rows up to 9,600 steps are an exact prefix of the 19,200-step curve.
- Each frozen-decoder record was re-verified against its training evaluation: identical configuration and evaluation protocol, identical scenario seeds and initial-state digests, 200 decision steps and the mean of the per-scenario rates.
- No independent confirmation panel, blind-test evaluation or confirmation-selected weight was read.

## Procedure

1. Freeze the current ``confirm_sequential_decoder.protocol()`` register, the 9,600/19,200 budget pair, the development validation panel 90500-90507, and SHA-256 digests of the code and decoder archives. A different existing registration is never overwritten.
2. For every one of the 16 (architecture, training seed, speed) cells, train from scratch for 9,600 environment steps with the frozen ``common | settings[actor]`` through ``run_paper_mobile.run_cell`` and persist the final training state.
3. Decode each 9,600-step policy with the frozen initial sequential decoder on the eight development scenes (200 decision slots of 0.5 s) and cache the per-scenario delivered JT-deduplicated rate.
4. Restore ``models/training_state.pt`` (optimizer, environment snapshot and RNG) and continue the same cell to 19,200 environment steps with no other setting changed.
5. Verify that the complete logged training curve up to 9,600 steps is a row-exact prefix of the 19,200-step curve, that the resumed configuration differs only in the experiment name, the step budget and the resume path, and that both evaluations share one test-protocol id.
6. Decode the 19,200-step policy on the same eight scenarios and pair the budgets by architecture, training seed, speed and scenario.
7. Report per-seed/scenario before-and-after rates, paired bootstrap intervals over whole training seeds and scenarios with shared draws across speeds, and the recorded checks and limitations.

## Limitations

- Development evidence only: scenes 90500-90507 and training seeds 137/251 were already used for development. No independent confirmation panel, blind-test evaluation or confirmation-selected weight is read, and these results are not a confirmation of any hypothesis.
- Two training seeds and eight scenarios per speed. The paired interval resamples whole training seeds and scenarios, so it describes this registered panel and seed set rather than a population of training runs; narrow intervals on two seeds are not evidence of a resolved budget effect.
- The decoder is frozen: causal ridge archive, fixed per-speed anchor, greedy conditional decoding and teacher-scene centering. Only the 9,600/19,200-step actor network enters the decoder scores, so this measures the frozen pipeline's sensitivity to budget, not decoder retraining or checkpoint selection.
- The 19,200-step policy is one exact continuation of the 9,600-step policy. The check is a row-exact logged curve prefix plus resumed-state and configuration identity, not a bitwise replay of every internal tensor or RNG draw.
- The metric is deterministic 100-second delivered team Sum Rate with each JT payload counted once (deduplicated). It excludes QoS weighting, stochastic execution and wall-clock timing.
- Cached cells are reused only after re-verification against the frozen registration. A changed source, decoder archive or setting requires a fresh study directory; existing locks are never overwritten.
- The frozen register was registered on its own panel. This study reuses only ``protocol()`` and the development teacher/ridge archives; it does not open the independent confirmation scenes.

## Artifacts

[Per-seed/scenario before and after rates](paired.csv) · [summary](summary.json) · [frozen registration](registration.json)

Reproduce from the repository root:

```powershell
python scripts/compare_sequential_budgets.py freeze
python scripts/compare_sequential_budgets.py run --jobs 1
python scripts/compare_sequential_budgets.py report
```
