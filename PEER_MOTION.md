# Mobility, peer CSI and held decisions

This study uses the main capacity panel in [PEER_CSI.md](PEER_CSI.md) and the
physical protocol, causal controls and actor checkpoints in [PEER_MAPPO.md](PEER_MAPPO.md).
The physical simulator and old policies stay unchanged. All decisions last 100 ms.
The nine mode and Top-L actions use the ranking in the latest report every 10 ms.
One sample of throughput is the time average of delivered system Mbps on a whole
trajectory. JT data is counted once. The old run.json change_fraction uses radio steps
as its denominator. The new results.csv switch column always uses consecutive
decisions and counts changes of either mode or L.

## Design

The controller aligns the last four sets of observations to the five current AP
identities. Missing APs have zero values with an availability flag. No future
waypoint, true velocity, in-flight report or instantaneous CSI enters the actor.
Displacement between arrived locations gives a speed estimate. A 32-point isotropic
angular average gives a power correlation proxy at the nominal local pilot-to-data
delay. Reset assumes zero speed until a second report arrives. The other added
features include reported age, pilot quality times predicted power correlation,
the strongest competing users and changes in reported log gain. The existing
controller-side summaries are assumed available without a separate broadcast.

The ST actor computes temporal attention on each AP track and spatial attention
over the five final representations. The matched MLP compresses each identical
track using shared dense weights and mixes the five outputs with a dense layer.
The GRU arm retains spatial attention. The current arm masks the first three frames
and the slow-gain difference but retains displacement-based speed. The blind_speed
arm masks only the four explicit speed and CSI fields, so indirect mobility cues remain.

A greedy rollout provides training states. Every decision samples a focal UE and
holds 29 requests and exogenous draws fixed while measuring net delivered Mbps
for NC, CB-L2, JT-L2, JT-L3, CB-L3 and the original greedy action. Five small
regressors estimate differences from greedy. Above a predicted 1 Mbps improvement
the best proposal replaces a demonstration label. No simulator branch, gain model,
or greedy allocator runs inside a learned actor at deployment. The PPO stage
reuses peer_train.sample and peer_train.update with the existing critic and team
reward. The final checkpoint is fixed. The init checkpoint isolates imitation.

## Reproduction

Run from the repository root using the project Python environment. The local
historical checkpoints and input traces are generated artifacts. The old weights,
training configurations and frozen confirmation manifest live under
analysis_outputs/peer-control-development-v1 and analysis_outputs/peer-light-v1.
The original speed trajectories under analysis_outputs/peer-speed-development-v1
were produced at e41175b. The confirmation layouts 26121301 through 26121320
are retired. Use fresh output directories. Keep completed evaluation directories
to resume an interrupted job with the same inputs.

The training labels use 200 layouts and 40 reserved calibration layouts. Every
group of eight layouts covers all eight speeds exactly once. Calibration layouts
differ between speeds. For policy evaluation the same layout IDs are paired at
every speed. See [registration](configs/motion_stages.json) for the seed pools.
Commands below use PowerShell. Limit concurrent jobs to available memory.

```powershell
$p = '.venv/Scripts/python.exe'
$d = 'analysis_outputs/peer-motion-v1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $p -B scripts/motion_eval.py --root "$d/repro" --steps 500 --methods attention attention_init dense dense_init paper_gain paper_gain_init greedy corrected-greedy rssi-dc --compare-old --jobs 10
& $p -B scripts/motion_probe.py --trial grid --root "$d/probe-grid-final" --jobs 5
& $p -B scripts/motion_probe.py --trial focal --root "$d/probe-focal" --jobs 5
& $p -B scripts/motion_probe_aging.py --root $d
& $p -B scripts/motion_probe_audit.py --root $d
& $p -B scripts/motion_account.py --root "$d/account" --jobs 2
& $p -B scripts/motion_mechanism.py --study $d --root "$d/mechanism"
& $p -B scripts/motion_data.py --root "$d/mix" --jobs 16 --layouts 240 --count 20
& $p -B scripts/motion_credit.py --root "$d/net" --data "$d/mix"
& $p -B scripts/motion_calibration.py --root "$d/calibration"
& $p -B scripts/motion_data.py --root "$d/single15" --jobs 7 --layouts 240 --count 20 --speeds 15
& $p -B scripts/motion_credit.py --root "$d/credit15" --data "$d/single15"
$pilot = @('--seeds','827','--updates','4','--epochs','10')
& $p -B scripts/motion_train.py --root "$d/screen" --labels "$d/net" --kinds st mlp current blind_speed gru @pilot
& $p -B scripts/motion_train.py --root "$d/legacy" --labels "$d/net" --kinds st --teacher legacy @pilot
& $p -B scripts/motion_train.py --root "$d/fit15" --labels "$d/credit15" --kinds st --ppo-speeds 15 @pilot
& $p -B scripts/motion_eval.py --root "$d/pilot" --models "$d/screen" --methods st mlp st_init mlp_init --seeds 827 --jobs 9
& $p -B scripts/motion_eval.py --root "$d/ablation" --models "$d/screen" --methods current blind_speed gru --seeds 827 --jobs 5
& $p -B scripts/motion_eval.py --root "$d/legacy-eval" --models "$d/legacy" --methods st --seeds 827 --jobs 5
& $p -B scripts/motion_eval.py --root "$d/eval15" --models "$d/fit15" --methods st --seeds 827 --jobs 6
& $p -B scripts/motion_train.py --root "$d/fit" --labels "$d/net" --kinds st mlp
& $p -B scripts/motion_train.py --root "$d/time-fit" --labels "$d/net" --kinds current gru
& $p -B scripts/motion_history.py --root "$d/history" --bank "$d/mix" --models "$d/fit"
& $p -B scripts/motion_eval.py --root "$d/dev" --models "$d/fit" --methods st mlp st_init mlp_init --speeds 0 3 10 15 20 30 --jobs 14
& $p -B scripts/motion_eval.py --root "$d/time-dev" --models "$d/time-fit" --methods current gru --speeds 0 3 10 15 20 30 --jobs 7
& $p -B scripts/motion_ablate.py --root "$d/ablation-stats" --study $d
& $p -B scripts/motion_join.py --root "$d/development" --arm "$d/dev" st mlp --arm analysis_outputs/peer-speed-development-v1 attention dense paper_gain greedy rssi-dc corrected-greedy
& $p -B scripts/motion_stats.py --csv "$d/development/results.csv" --root "$d/development/figures" --methods st mlp attention dense paper_gain greedy rssi-dc corrected-greedy --seeds 827 137 431 --layouts 87501 87509 87519 87520 --speeds 0 3 10 15 20 30 --label 'Development, 5 s'
```

The legacy arm takes its demonstration inputs from the mixed bank and recomputes
labels with the original credit-v2/features.pt. Its recorded label-file digest
identifies the input archive. The teacher field indicates this substitution.

A separate exploratory PPO variant samples two independent action sequences
under one exogenous scenario. Each trajectory uses the other's system rate as
a baseline, with the difference divided by 60. This retains 1,920 training
decisions but reduces distinct deployments from 96 to 48 and balances speeds
over two updates. The mean signed reward cancels. Use train_sum_mbps for the
sampled training throughput. The paired variant is ineligible for the registered
confirmation. Run the remaining comparisons after the long validation jobs.

## Validation and conditional confirmation

Use a separate four-layout, 100-second validation sweep at the slow, training
and fast speeds. Evaluate deterministic controls once per layout and speed.
Resample training seeds and layouts independently, sharing draws across methods
and speeds. Report marginal percentile intervals conditional on the common bank.
Use the ratio of means for percent gains. Average seeds within a layout for wins.

```powershell
$val = @('--layouts','27620000','27620001','27620002','27620003','--speeds','3','15','30','--steps','10000')
& $p -B scripts/motion_eval.py --root "$d/valid-ref" --methods greedy attention paper_gain @val --jobs 5
& $p -B scripts/motion_eval.py --root "$d/valid-extra" --methods dense corrected-greedy rssi-dc @val --jobs 4
& $p -B scripts/motion_eval.py --root "$d/valid" --models "$d/fit" --methods st mlp @val --jobs 8
& $p -B scripts/motion_join.py --root "$d/validation" --arm "$d/valid" st mlp --arm "$d/valid-ref" attention paper_gain greedy --arm "$d/valid-extra" dense corrected-greedy rssi-dc
& $p -B scripts/motion_stats.py --csv "$d/validation/results.csv" --root "$d/validation/figures" --methods st mlp attention dense paper_gain greedy rssi-dc corrected-greedy --seeds 827 137 431 --layouts 27620000 27620001 27620002 27620003 --speeds 3 15 30 --label 'Validation, 100 s'
$gate = @('--root',"$d/gate",'--models',"$d/fit",'--validation',"$d/validation")
& $p -B scripts/motion_gate.py screen @gate
& $p -B scripts/motion_pair.py --models "$d/fit" --root "$d/paired"
& $p -B scripts/motion_eval.py --root "$d/paired-dev" --models "$d/paired" --methods st mlp --jobs 6
& $p -B scripts/motion_eval.py --root "$d/valid-pair" --models "$d/paired" --methods st mlp @val --jobs 8
& $p -B scripts/motion_eval.py --root "$d/valid-init" --models "$d/fit" --methods st_init @val --jobs 4
& $p -B scripts/motion_eval.py --root "$d/valid-time" --models "$d/time-fit" --methods current gru @val --jobs 6
& $p -B scripts/motion_ablate.py --root "$d/full-ablation" --study $d
& $p -B scripts/motion_latency.py --models "$d/fit" --temporal-models "$d/time-fit" --root "$d/latency-idle" --host-load 'After simulation jobs finished'
& $p -m unittest discover -s tests -v
```

The separate screen, freeze and run actions check the candidate, source and
panels. Only after a passing screen use motion_gate.py freeze and then
motion_gate.py run with the same arguments. A validation panel provides
development evidence only. Do not select seeds or checkpoints from the blind
panel. Keep RSSI dynamic in every comparison.

```powershell
& $p -B scripts/motion_gate.py freeze @gate
if ($LASTEXITCODE -ne 0) { throw 'No authorized freeze' }
& $p -B scripts/motion_gate.py run @gate --jobs 16
if ($LASTEXITCODE -ne 0) { throw 'Incomplete panel' }
$layouts = 27630000..27630019
& $p -B scripts/motion_stats.py --csv "$d/gate/confirmation/results.csv" --root "$d/paper" --methods st mlp attention dense paper_gain greedy rssi-dc corrected-greedy --seeds 827 137 431 --layouts @layouts --speeds 3 10 15 20 30 --label 'Independent, 100 s'
```
