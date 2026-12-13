# Physical peer CSI development study

This opt-in study uses the physical downlink in `configs/peer_csi.json`. Keep its
engineering scenes separate from the historical paper and NC-switch studies.
No blind test panel is defined here. All baselines use deterministic execution.

## Protocol

Thirty moving UEs select NC, CB or JT with Top-L clusters in a 30-AP deployment.
Each AP has four antennas and at most four streams. Use equal power per active
stream, 20 MHz, 1.9 GHz, 15 m/s, 10 ms decisions and 2.5 ms radio blocks.
The two panels draw per-AP capacities from 70–130 or 45–95 Mbps. The uplink
and downlink have independent service budgets at that AP's rate. These are
model assumptions. One episode lasts 100 s. Average the sum of delivered
UE rates over time and then over the four engineering scenes.

* NC and CB carry one payload. NC uses local CSI. CB requests bilateral CSI
  between its primary AP and each protecting AP. At most two protection
  weights are retained at each protecting AP. A valid pair of reports must be
  available by transmission time. Otherwise that protection is unavailable.
* JT requests a clique of APs and transmits one payload copy per serving AP.
  Every copy consumes link capacity. One delivered bit counts once for the UE.
* In `matrix` mode a participating AP uploads one 496-byte message per radio
  block. It contains a 16-byte header and 30 × 4 complex estimates with 16 bits
  per component. The CPU forwards a copy per distinct directed AP edge.
  Overlapping requests share messages. Both directions incur serialization
  and latency. Receivers can use a previous compatible report up to 30 ms old.
* In `pilot` mode each message carries 10 × 4 despread pilot observations,
  176 bytes total. Receivers are assumed to know the slow gains and pilot map.
  In `local` mode CB only uses a local protection score. JT still uses matrices.
  These are controls for the full-matrix implementation, whose message size
  should not be interpreted as a lower bound on coordination traffic.
* Each UE offers up to 80 Mbps with a 20 ms prefetch target. Pending and
  radio-ready copies share a 100 ms buffer at each AP's service rate.
  A changed serving set can discard old copies and replay missing data.
  The discard metric includes rejected admissions and invalidated copies.

The default `peer_csi=off`, zero prefetch target and original power rule
preserve the previous radio path. The historical source lock remains frozen.
Use its original revision for historical reproduction.

## Reproduction

Run from the repository root with the project environment active. Lower
`--jobs` for machines with fewer cores or limited RAM. Keep each fresh study
in its own output directory. Baseline reuse requires matching source hashes.

```powershell
python -B scripts/peer_study.py --jobs 14
python -B scripts/peer_study.py --kind pilot --methods CB_L2 CB_L5 --jobs 4
python -B scripts/peer_study.py --kind local --methods CB_L2 CB_L5 --jobs 4
python -B scripts/peer_summary.py --controls
python -B scripts/peer_cadence.py --jobs 16
python -B scripts/peer_counterfactual.py --background greedy
python -B scripts/peer_counterfactual.py --background gap
```

The nine fixed policies share one mode and cluster size across all UEs.
AP membership follows the current reported ranking. The gap heuristic uses
the two strongest reported slow gains. Below 3 dB it chooses JT-L2, from 3 dB
to below 10 dB it chooses CB-L2, and otherwise it chooses NC. The centralized
greedy comparator ranks upgrades against NC by modeled net rate and reserves
reported capacity, streams and protection slots in one pass. Its information
set is larger than an individual actor's. It does not observe future channels.

The cadence check starts from the same per-UE greedy decision as the 10 ms
reference. It either keeps each user's mode and L throughout the trajectory
or refreshes them every 50 ms from its own reported state. AP membership
continues to follow the Top-L ranking in all cases. This comparison separates
decision frequency from user heterogeneity. It cannot establish the value of
planning ahead, since the policies are all myopic. Use a fresh output root.
The default is `analysis_outputs/physical-peer-cadence-v1/`.

The offline diagnostic samples 12 UE-time pairs per scene over six seconds.
Hold the other 29 users' actions fixed on both steps and replay a shared
channel realization. Enumerate nine actions for the greedy background and
three for the gap background. Compare the immediate winner against the best
two-step sequence, giving both the optimal second action. This uses hindsight
and cannot be reported as a causal policy or scaled by the number of UEs.

## Paired MAPPO pilot

```powershell
python -B scripts/peer_pilot.py
python -B scripts/peer_actor_eval.py --root analysis_outputs/physical-peer-pilot-v1 --jobs 12 --horizon 10000
python -B scripts/peer_pilot.py --balance-modes --root analysis_outputs/physical-peer-pilot-balanced-v1
python -B scripts/peer_actor_eval.py --root analysis_outputs/physical-peer-pilot-balanced-v1 --jobs 12 --horizon 10000
python -m unittest discover -s tests -v
```

The pilot scripts default to CUDA training and CPU evaluation. Use
`--device cpu` for CPU training. The training output root must be new.
All variants receive the same observations, flat nine-action head, initial
MLP critic, training budget and greedy demonstration set. The demonstration
set contains the first six decisions of each deployment from 73000 to 73159.
The balanced arm only changes the pretraining cross-entropy weight by the
inverse square root of each mode's frequency, pooling cluster sizes.
The PPO objective remains team sum rate. The temporal actor uses the self
token. Readout 2 also keeps the five ordered current AP tokens.

Compare the fixed post-imitation and final PPO checkpoints separately.
Default training uses one seed, four workers, 64 decisions per episode and
16 updates. The 100 s engineering rollout is much longer than a training
episode. These short fits have no validation search or test-set selection.
The two arms are exploratory and share their evaluation scenes.

The baseline summaries, traces, run settings and source digests are in
`analysis_outputs/physical-peer-csi-v1/`. Actor summaries are under each
pilot root's `evaluation/` directory. The actor evaluator checks the baseline
inputs and full-horizon trajectory identities. The study driver checks
per-step AP power, stream limits, directional capacity and copy conservation.
Generated outputs stay out of version control.
