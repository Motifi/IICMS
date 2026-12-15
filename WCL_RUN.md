# Reproducing the mobility study

Use a separate checkout for a replication. The [system model](WCL_MOBILITY.md)
and [initial stages](configs/wcl_stages.json) define the assumptions and the
retired panels. This page describes an opt-in experiment. Existing MAPPO
training commands retain their original radio path.

## Setup and inputs

Run from the repository root with Python 3.11, the packages in
[requirements.txt](requirements.txt), and a CUDA-enabled PyTorch build for
training. The development host used NumPy 1.26.4 and PyTorch 2.9.1+cu130.
Keep Python sources and the physical and stage JSON files in LF format.
Exact hashes in a study refer to its own local file bytes. Array archives,
durations, GPU training, ordering of completed workers and regenerated file
hashes can vary across machines.

The historical controls need the original `final.pt` and `completed.json`
in `analysis_outputs/peer-motion-v1/{fit,paired}/<seed>/<kind>/`. The combinations
are `fit/st`, `paired/st` and `paired/mlp`, each for seeds 827, 137 and 431.
Use the local research bundle or the [previous study](PEER_MOTION.md) to
supply these. An empty clone does not contain generated weights. Only load
trusted checkpoints. The new models and all trial records remain outside Git.

The examples use PowerShell. `wcl_host.py` restricts its own Windows process to
the highest efficiency-class number returned by `GetSystemCpuSetInformation`
and intersects that mask with its current allowance. The current implementation
supports one Windows processor group. It sets the numerical thread counts to
one for the child. The simulation workers independently check the inherited
mask. On Linux it preserves the CPU set supplied by the caller. The wrapper
is optional. When calling the underlying scripts directly, set BLAS thread
counts and use the platform's process placement tools as needed.

```powershell
$py = ".venv/Scripts/python.exe"
$hostScript = "scripts/wcl_host.py"
$d = "analysis_outputs/wcl-v2"
& $py $hostScript probe
& $py -m unittest discover -s tests -v
```

For a short deployment check, extract the demo bundle at the repository
root. It contains the graph weights and their manifests. This run compares
the graph with two deterministic rules on one **development** layout. It
requires neither the original MAPPO checkpoints nor the teacher. The seed
argument selects an existing student. For another run supply a fresh output
path.

```powershell
& $py $hostScript wcl_eval --root "$d/demo" --recipes configs/wcl_demo.json --layouts 87501 --speeds 3 15 30 --steps 200 --seeds 827 --jobs 2
if ($LASTEXITCODE) { throw "Incomplete deployment check" }
Get-Content "$d/demo/completed.json"
```

## Generate and fit

Start each training stage in a fresh output directory. Stop on any nonzero exit.
With the complete local bundle, run the audit and skip the training commands.
The fitting set is the first 1,024 layouts. The remaining 128 are diagnostics
and never supply training labels. These commands use the three final seeds.
The ordinary regression model uses the same two trajectories without either
difference penalty.

```powershell
& $py $hostScript wcl_data --root "$d/bank" --layouts 1152 --jobs 10
& $py $hostScript wcl_fit --bank "$d/bank" --root "$d/fit2"
& $py $hostScript wcl_fit --bank "$d/bank" --root "$d/mse2" --pair 0 --user 0
& $py $hostScript wcl_teacher --bank "$d/bank" --fit "$d/fit2" --root "$d/labels2"
& $py $hostScript wcl_teacher --bank "$d/bank" --fit "$d/mse2" --root "$d/labels-mse2"
& $py $hostScript wcl_distill --bank "$d/bank" --labels "$d/labels2" --root "$d/direct2"
& $py $hostScript wcl_distill --bank "$d/bank" --labels "$d/labels-mse2" --root "$d/direct-mse2" --kinds graph
& $py $hostScript wcl_adapt --root "$d/adapt-st" --response "$d/fit2" --kinds st
& $py $hostScript wcl_adapt --root "$d/adapt-mlp" --response "$d/fit2" --kinds mlp
& $py $hostScript wcl_audit
```

The audit checks all 1,152 bank archives, source manifests, training and
diagnostic assignments, model hashes, MAPPO initializations, per-update
scenario hashes, resource maxima and fixed terminal checkpoints. The adaptation
starts from a previous network and uses a freshly initialized optimizer.
Sampling counts exclude earlier training and do not imply equal compute.

## Independent checks

The pilot and intervention diagnostics use a different set of development
layouts. The recorder observes the running simulation passively. Hidden
channels are read for offline error scoring only. The comparison of twin and
independent noise uses the conditional variance at each fixed history.
A latency run takes a JSON recipe list with a named background actor. Only that
actor drives the simulation. The other actors consume the same arrived reports
in a randomized order. Host timings depend on concurrent work, software and CPU.

```powershell
& $py $hostScript wcl_diagnostics --root "$d/mechanisms" --jobs 2
& $py $hostScript wcl_pair_stats --root "$d/ranking"
& $py $hostScript wcl_latency --root "$d/time-host" --recipes configs/wcl_timing.json --background graph --layouts 87501 87509 87519 --steps 500 --speeds 3 15 30
& $py $hostScript wcl_latency --root "$d/time-mixed" --recipes configs/wcl_demo.json --background graph --layouts 87501 87509 87519 --steps 500 --speeds 12 24 --profile mixed96
& $py $hostScript wcl_latency --root "$d/time-long" --recipes configs/wcl_long_timing.json --background graph-long --layouts 87501 87509 87519 --steps 500 --speeds 3 15 30
```

The first timing job includes the three-round teacher and needs all the
model files. All three jobs use the main 70–130 Mbps panel. The second changes
propagation to time the mixture solver. The separate stress experiment below
also reduces link capacities. The third profiles 192-tap prediction and uses
the corresponding graph policy as the background. For each track the first three joint actions
are reported as startup. The timing harness logs every radio call, including
startup. The elapsed times are host measurements with no imposed processing
delay or real-time scheduling in the simulator.

## Finite arrays and single-user interventions

The [pilot geometry](WCL_PILOTS.md) and [cluster results](WCL_CLUSTERS.md)
use ideal synchronous estimates and unrestricted relative branch powers.
These scripts run independently of the learned policy. Omit `--bank`
or `--measurements` to restrict the corresponding calculation to synthetic
inputs. For a fresh run, use output directories that do not exist yet.

```powershell
& $py $hostScript wcl_geometry --measurements "$d/mechanisms" --output "$d/geometry"
& $py scripts/wcl_nulling.py --output "$d/nulling"
& $py scripts/wcl_clusters.py --output "$d/clusters" --bank "$d/bank"
```

To measure what an additional JT site changes in the physical simulator,
install the graph demo weights. The following development diagnostic
requires no prior MAPPO or response model. The smoke check replays the
same joint action with and without the recorder and verifies identical
delivery, loads and scenario hashes. The full diagnostic uses 32 layouts at
3, 15 and 30 m/s, with the same graph seed 827 throughout.

```powershell
& $py scripts/wcl_branches.py --output "$d/forks-check" --smoke
if ($LASTEXITCODE) { throw "Failed recording check" }
& $py scripts/wcl_branches.py --output "$d/forks"
```

Each scenario starts with five 100 ms graph decisions. At the sixth
decision, keep 29 requests unchanged and try NC, JT-L2 and JT-L3 for
the remaining user. Repeat for each user from the same saved history,
sharing a single copy of the original rollout. With 60 alternatives per
scenario this takes 6,336 windows including warmup. The output retains
the per-user deliveries, downlink and uplink costs, peak checks and
40 local predictions per original decision. The latter are recorded
at the three sites with the strongest initially reported gains for each user.

For each geometry use the upper bound on the equal-speed retained fraction
in [the cluster calculation](WCL_CLUSTERS.md). The two groups are at or
above 0.5 and below 0.5. This ideal score is computed offline with the
nominal speed. The controller cannot read the score. The recorded projection
uses simultaneous local estimates before exchange, with the three reported
sites held fixed for this calculation. The simulator still refreshes its
ranking and applies actual transmission, control and queue rules.
The summary reports 50,000 paired layout resamples with all users and
speeds retained together. The groups differ in propagation and congestion.
Group differences are descriptive, while the two alternative actions for
the same user are directly paired. A single user's one-window change
does not establish a simultaneous joint improvement or a long-run gain.

## Validation, registration and execution

`configs/wcl_validation.json` specifies an array of recipes. Every entry in the
main design must appear unchanged in validation. The additional stress and
offset panels use distinct, predeclared layouts. The following commands are
for a new replication in an empty destination. Once panels have been used,
future tuning requires new panels and a new registration.

```powershell
& $py $hostScript wcl_eval --stage validation --recipes configs/wcl_validation.json --root "$d/validation" --jobs 10
if ($LASTEXITCODE) { throw "Incomplete validation" }
$design = Get-Content configs/wcl_design.json -Raw | ConvertFrom-Json
$primary = $design.primary
& $py $hostScript wcl_stats --root "$d/validation" --output "$d/validation-analysis" --selected $design.selected --primary @primary
if ($LASTEXITCODE) { throw "Incomplete analysis" }
Get-Content "$d/validation-analysis/gate.json"
& $py $hostScript wcl_confirm --root "$d/frozen" register --design configs/wcl_design.json --validation "$d/validation"
if ($LASTEXITCODE) { throw "No registration" }
```

Record the printed SHA-256 independently before starting. Registration reads
every validation trace and checks the gate. It fixes the selected controller,
model and data lineage, analysis code, source files and the three run matrices.
Save the same signature across interruptions. The run command resumes only
matching, verified records. A completed trajectory is never overwritten by a
second run. It aggregates results only after all three panels have finished.
A replication of a previously observed panel does not give another independent
test.

```powershell
$signature = Read-Host "Registered SHA-256"
& $py $hostScript wcl_confirm --root "$d/frozen" run --signature $signature --jobs 10
if ($LASTEXITCODE) { throw "Incomplete study" }
Get-Content "$d/frozen/completed.json"
```

Each panel contains `config.json`, `source_sha256.json`, `results.csv`,
`completed.json` and a directory of compressed trajectories plus metadata.
The sibling `-analysis` directory includes per-speed, per-seed and per-layout
tables, paired contrasts, retention and diagnostic intervals. See
`analysis.json` for physical maxima, CPU placement, bootstrap settings,
the evaluation role and file hashes. Keep the 100 ms window separate from
the 10 ms radio step and the 2.5 ms air block. Only the first panel supplies
the registered primary conclusions.
Where all four greedy radio combinations are included, `factorial.csv`
reports the paired prediction and radio effects in both orders and the
additional controller effect at fixed radio settings.
For matched 64- and 192-tap graph and ST configurations, `history.csv`
holds the controller or prediction length fixed in separate comparisons.

## Figures

Run the plotter after the top-level completion record has been written.
It checks registered panel and table hashes and rechecks the compressed
trajectories used by the empirical CDF. The curves pool UE time averages
for display. A layout and a training seed remain the inference units.
Resource ratios in `accounting.csv` divide the sums of bits. Uplink traffic
is reported separately. Plot files include EPS, PDF, SVG and PNG.

```powershell
& $py $hostScript plot_wcl --root "$d/frozen" --output "$d/figures"
```
