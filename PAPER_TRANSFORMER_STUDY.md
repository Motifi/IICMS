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

## Does history change a deployed action?

The fixed-checkpoint intervention repeats the latest observation four times. On each original trajectory it compares the two nine-action distributions and counts greedy action changes. If any action changes, a second rollout measures the resulting closed-loop throughput. Otherwise identical actions, initial states and random draws give identical trajectories by induction. The unmodified branch must reproduce the stored action counts and delivered Mbps for every scene. This measures the deployed decision rule's sensitivity to past observations. Training a separate one-frame model answers a different question.

For the shared four-frame actors trained for 9,600 steps without the peer baseline, all four speeds had zero changed decisions and zero change in delivered throughput. Each actor and speed covers two training seeds, eight scenes per seed, and 96,000 UE decisions. The Transformer mean total variation distance between the nine-action distributions was 0.00091, 0.00138, 0.00412 and 0.00669 at 0, 5, 15 and 30 m/s. The matched MLP values were 0.00446, 0.01108, 0.01792 and 0.02663. The observed deployment failure is at the deterministic decision stage despite nonzero probability sensitivity. The result applies to these development checkpoints.

```powershell
.\.venv\Scripts\python.exe scripts/probe_paper_actor_history.py $fourFrameNoPeerPanel --output analysis_outputs/paper_mobile/history_intervention_p0
```

## Auxiliary prediction of the next AP distances

After the four-frame intervention, a separate development study added a five-output linear forecast head to each shared actor. The training targets are distance changes for current APs with a matching ID in the next arrived report, measured in units of 10 m. Training excludes missing APs and transitions that reset an environment. Both actors receive the same weight (0.2) on the masked smooth L1 loss during each PPO update. Deployed actions still use the same nine logits from the current and past reports. There are two training seeds, eight development scenarios at each speed, and 9,600 environment steps per model. The candidate was developed independently of the blind panel.

At 30 m/s the Transformer forecasts distance changes with 4.92 m RMSE, compared with 10.55 m for persistence and 8.51 m for the matched MLP. Repeating the current report changes 20,438 of 96,000 Transformer decisions; full history adds 15.47 Mbps relative to that same checkpoint with repeated reports. The matched MLP changes zero decisions under the intervention. Across the paired training seeds the auxiliary Transformer **loses 8.03 Mbps** against the existing Transformer without prediction supervision (95% interval −17.70 to 0.00). The other three speeds have zero throughput change against the existing Transformer. This variant establishes a deployment effect of history at 30 m/s and falls short of improving throughput over its predecessor.

```powershell
.\.venv\Scripts\python.exe scripts/run_motion_auxiliary.py smoke
.\.venv\Scripts\python.exe scripts/run_motion_auxiliary.py dev --jobs 2
.\.venv\Scripts\python.exe scripts/probe_paper_actor_history.py analysis_outputs/paper_mobile/motion_forecast_dev --output analysis_outputs/paper_mobile/motion_intervention
```

## Paired simulator credit for instantaneous team PPO

At each training decision the actor samples the factual joint action. A separate RNG uniformly selects five focal UEs. A second copy of the paper simulator replaces their actions by NC, preserves the other 25 sampled actions and uses the same mobility, channel and backhaul realization. The alternative profile is fixed before either rate is measured. Only the focal UEs contribute to the PPO actor update, with the factual minus reference delivered team rate as their advantage before normalization. The centralized MLP critics train on the factual team returns. Test-time decisions use one decentralized actor per UE and the ordinary simulator.

Conditional on the pre-action state and all nonfocal actions, the reference contains none of the five focal actions. This supplies an action-independent control variate for each selected UE. Credit is shared within the selected group. Each training step consumes two radio evaluations, so the 4,800-policy-step candidate is compared with ordinary PPO at both 4,800 policy steps and 9,600 radio evaluations. Both actors use identical group size, training seeds, development scenes and budgets. This construction uses the paper radio's action-independent channel/mobility processes and instantaneous transport model.

```powershell
.\.venv\Scripts\python.exe scripts/run_paper_paired_credit.py dev --jobs 4
.\.venv\Scripts\python.exe scripts/compare_paper_paired_credit.py control $pairedPanel --jobs 3
.\.venv\Scripts\python.exe scripts/compare_paper_paired_credit.py report $pairedPanel --ordinary-9600 $fourFrameNoPeerPanel
```

## Training-only causal search teacher

The transfer experiment fits both four-frame actors to the nine action scores of a centralized search policy. It uses 16 training-only scenarios per speed (410000–410015); four additional scenarios (410016–410019) measure imitation error. The search uses independently generated channel draws conditional on arrived reports. It receives no realized future propagation samples. Each architecture sees the same local observation at deployment. Training fixes the softmax temperature at 5 Mbps, uses 40 supervised epochs, then starts PPO from the distilled actor with a fresh optimizer and ordinary team-rate returns. PPO gets 9,600 environment steps, with the same two development training seeds and eight development trajectories as its ordinary control. Teacher generation and supervised learning are additional work, shared across the two architectures. Evaluate each distilled policy both before and after PPO.

The independent test panel 103000–103019 is closed. A later candidate needs positive development gains over paper-reference MAPPO at every speed, three positive adjacent absolute gain changes and a positive fitted speed slope on separate calibration data to justify a fresh confirmation of the user's two hypotheses. All tested development variants and any departures from these criteria remain part of the study record.

```powershell
.\.venv\Scripts\python.exe scripts/collect_paper_teacher.py $fourFrameNoPeerPanel --out analysis_outputs/paper_mobile/causal_teacher_training_v1
.\.venv\Scripts\python.exe scripts/run_teacher_initialized_ppo.py analysis_outputs/paper_mobile/causal_teacher_training_v1 $fourFrameNoPeerPanel --out analysis_outputs/paper_mobile/causal_teacher_ppo_v1 --jobs 4
```
