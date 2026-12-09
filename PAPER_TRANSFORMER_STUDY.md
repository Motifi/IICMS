# Development experiment registered before training the new candidates

Use independent-UE current-frame paper MAPPO as the reference. Training and evaluation at 0, 5, 15, 30 m/s use the same radio, horizon, arrivals, optimizer hyperparameters, environment-step budget, per-UE critic and reward. No speed-dependent policy bonus or oracle channel. The shared actor averages the 30 UE policy gradients before clipping, with equal initialization and synchronized Adam states. Critics and their optimizer moments remain independent.

Compare independent current-frame MLP, shared current-frame MLP, shared residual temporal attention, and shared AP-track Transformer. The latter aligns physical AP identities, applies one temporal Transformer block and one spatial Transformer block, then a zero-initialized residual readout. The historical mobility encoder alone only uses attention over each AP track. Register the same tuning panel for all models (training seeds 137/251, eight 100 s development scenes 90500–90507). Record every result. Inspect 9,600 steps first. For further tuning, use a disjoint validation panel, then freeze source, weights/selection rule, numerical backend and hyperparameters before a single independent final panel. Do not select a different model at each speed. Relative gain denominator is the paired reference MAPPO mean. Report slope and all three adjacent differences, including negative ones.

Calibration and final inference are separate invocations of scripts/confirm_paper.py. The source and common step budget are identified before calibration. Use the same actor learning-rate grid of 0.0001 and 0.0003, fixed critic learning rate, training seeds 353 and 467 and validation scenarios 90600–90607 for each method. Choose one rate per method by mean delivered Mbps across all speeds with equal weights, using the lower rate for exact ties. A final lock binds these choices and is required before evaluating independently trained seeds 101, 211, 307, 419 and 523 on scenarios 103000–103019. The fixed final checkpoint rule requires no selection using test returns. A previously claimed blind seed panel cannot be reused with a different lock.

## History and capacity controls

The matched control gives both actors the same six features and validity mask for each AP track. With four observation frames, the MLP has 8,905 actor parameters and the Transformer has 8,857. Both use the flat nine-action policy, shared actor parameters and independent MLP critics. The one-step training objective uses delivered team Mbps with gamma zero. Deployment always covers 200 consecutive decisions. Each training seed and speed has its own policy.

The optional peer-action baseline fits an action-count regression on the other rollout environment. It conditions on the actions of all other UEs, with additional counts for those sharing the focal UE's primary AP. Training subtracts its held-out prediction from the advantage before PPO normalization. The deployed actor only consumes its reported AP tracks. The one-frame and four-frame studies cross the backbone with the presence of this training baseline.

```powershell
.\.venv\Scripts\python.exe scripts/run_paper_credit_study.py --frames 1 --jobs 2
.\.venv\Scripts\python.exe scripts/run_paper_credit_study.py --frames 4 --jobs 3
.\.venv\Scripts\python.exe scripts/calibrate_paper_backbones.py --jobs 2
```

The matched calibration gives each backbone two settings and uses the average rate across speeds, training seeds and scenes. The independent paper MLP uses the two original learning rates. The matched MLP and Transformer compare the two peer-baseline settings at a fixed actor learning rate of 0.0003. The primary budget is 9,600 steps. The 19,200-step sensitivity analysis resumes the four-frame peer-baseline runs and verifies that their first 9,600 steps reproduce the stored rollout curve.

The confirmation entry point takes the calibration directory produced above. Its freeze command binds the calibration cell hashes, selected settings, scenario and training seed panels, calibrated heuristic choices, and source hashes. The final command claims the shared test panel before any evaluation. Both commands run from the project root.

Generate the baseline choices from a paper development panel with the original actor and training seed 137. Each speed has nine fixed actions, twelve RSSI configurations and two coordinate-search budgets. Selection uses the eight calibration trajectories. The selected member of each family is evaluated once on the eight development trajectories.

```powershell
.\.venv\Scripts\python.exe scripts/extend_paper_credit_budget.py $fourFrameStudy --jobs 2
.\.venv\Scripts\python.exe scripts/calibrate_paper_heuristics.py $referenceDevelopmentPanel
.\.venv\Scripts\python.exe scripts/confirm_matched_backbones.py freeze $calibrationDirectory
.\.venv\Scripts\python.exe scripts/confirm_matched_backbones.py final $calibrationDirectory --jobs 3
```

After the final command completes, render the paired report and export each scenario's delivered rate, decisions, mode and cluster-size shares, transport usage and reported CSI age. Here `$finalPanel` is the directory containing the final run's `freeze.json`.

```powershell
.\.venv\Scripts\python.exe scripts/report_matched_confirmation.py $finalPanel
.\.venv\Scripts\python.exe scripts/export_paper_diagnostics.py --panel $finalPanel --heuristic-panel $finalPanel --output "$finalPanel/diagnostics" --strict
```

To time a particular allocation, run the following with the desired actor and pair of policy/radio devices. The short benchmark processes three updates of 400 steps and reports the median rollout and update times over the last two. The simulator's NumPy RNG and mobility logic still execute on the CPU with the CUDA radio backend.

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_paper_execution.py --matched-actor transformer --device cuda --radio cuda --workers 2 --horizon 200
```
