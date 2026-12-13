# MAPPO with held CoMP decisions

This is a development study layered on [the physical peer CSI protocol](PEER_CSI.md).
Use the same 10 ms physical step, 2.5 ms blocks, continuous mobility and reported
Top-L AP selection. A period of 10 holds the requested mode and L for 100 ms.
Local AP membership can still change on each physical step. The static RSSI
control freezes AP ranking for the full trajectory. All outputs are local.

## Interpretation

The manuscript's section III, equations (19)–(23), Algorithm 1 and section IV
define the original-policy reference. Its physical adaptation has 30 separate
actors, each with two 32-unit ReLU layers and a categorical head. Each actor
receives the most recently reported own rate, distances to five ranked APs and
the delivered copy rates at those APs. Each of the 30 critics receives the
concatenated observations. The parameter bank runs the separate networks in
one batched multiplication. The nine categories follow the environment order.

The paper did not specify a mobile peer-CSI protocol, these reporting delays,
the 100 ms policy interval, exact optimizer settings or the action enumeration.
The reference uses the physical implementation of the individual reward with
the QoS gate, coefficients 0.5 and 1, and overload on attempted fronthaul load
including prefetch and replay. Sample each user's QoS target uniformly from
2–20 Mbps in every arm. For each policy decision, average the component rewards
over the underlying radio steps and divide by 600 for optimization. The
evaluation always uses unscaled delivered system Mbps. Results cannot be
compared numerically to the manuscript's ideal-CSI figures.

Separate the following comparisons.

1. **Original policy adapted to the physical scenario.** Use `paper` with the
   individual reward and random initialization.
2. **Original architecture with a different objective and initialization.**
   Use `paper` with imitation and the team reward. Each UE retains a distinct
   policy. Exchangeable training examples increase the data per actor.
3. **Matched encoders.** Use `dense` and `attention` with the same five ordered
   AP tokens, categorical head, critic bank and team reward. These are shared
   actors. They assume controller-provided AP summaries derived from the latest
   arrived report, including pilot quality, competition, delay and load. The
   physical simulator does not separately charge dissemination of these extra
   features to UEs. Interpret this extension as a controller-side inference
   assumption. A deployment with over-air broadcasts needs its own accounting.
4. **Teacher ablation.** The basic teacher is the existing causal centralized
   greedy allocator. For the enhanced teacher, fix 29 actions and compare NC,
   CB-L2, JT-L2, JT-L3 and the original choice for one focal user under
   identical random draws. Regress each delivered sum-rate difference using
   only observable inputs. Revise greedy demonstration labels above a specified
   predicted margin in Mbps. No counterfactual simulations or estimators run
   at deployment. Multiple simultaneous changes can interact, so the
   training diagnostic cannot predict the joint policy's throughput.

The greedy policy has access to global reported information. It estimates
external costs and admits upgrades in descending net benefit. The RSSI rules
use primary gain divided by the sum of other gains with linear thresholds 1
and 20 and L=2. This is an implementation convention for RSSI+SC and RSSI+DC.
With SC, even the serving AP remains tied to the initial ranking during motion.
The additional local rule tries JT-L2 when the second AP appears idle or is
delivering only the requesting UE's data and chooses CB-L2 otherwise.

## Panels and checks

The imitation layouts are 75000–75191 by default. On-policy deployments are
drawn without replacement from 76000–85999. Counterfactual training uses
86000–86095 with the last 16 layouts reserved for estimating local gains and
choosing the transfer margin. They are training diagnostics. The four familiar
engineering seeds belong to `dev`. `calibration` uses 74440–74447 and
`validation` uses 74800–74807. No blind panel is exposed by these commands.

The driver checks power, streams, fronthaul budgets and JT delivery on the
constituent microsteps. Each assessment checks model
hashes, source digests, trajectory identity and baseline traces. The primary
result is each training run's fixed final actor. The `init` checkpoint isolates
the effect of the imitation stage. Do not pool exploratory runs across
training objectives, horizons, different panels or model selection rules.

## Commands

Run with the project Python environment active. Use fresh output directories.
The example uses CUDA training. Reduce evaluation or label-generation jobs for
limited host RAM. The number of training workers affects the training budget.

```powershell
$d = 'analysis_outputs/peer-control-development-v1'
python -B scripts/peer_control.py --root "$d/controls" --jobs 16 --policies greedy:5 greedy:10 rssi-dc:10 rssi-sc:10 greedy:20 local:10
python -B scripts/peer_teach.py --jobs 8
python -B scripts/peer_train.py --root "$d/original-827" --kinds paper --updates 24 --workers 10 --length 20 --period 10 --ppo-epochs 5 --lr 0.002 --critic-lr 0.001 --reward paper
python -B scripts/peer_train.py --root "$d/original-long827" --kinds paper --updates 96 --workers 8 --length 10 --period 10 --ppo-epochs 8 --lr 0.002 --critic-lr 0.001 --reward paper --entropy 0.001
python -B scripts/peer_interventions.py --jobs 8
python -B scripts/peer_credit.py --root "$d/credit-v2"
$train = @('--kinds','attention','dense','paper','--epochs','16','--updates','12','--workers','8','--length','20','--period','10','--ppo-epochs','3','--lr','0.0001','--critic-lr','0.001','--reward','team')
python -B scripts/peer_train.py --root "$d/warm-827" @train
python -B scripts/peer_train.py --root "$d/credit-827" --credit "$d/credit-v2" @train
python -B scripts/peer_assess.py --root "$d/paired" --reference "$d/controls" --jobs 8 --models "$d/original-827/paper/final.pt" "$d/warm-827/attention/final.pt" "$d/credit-827/attention/final.pt" "$d/credit-827/dense/final.pt" "$d/credit-827/paper/final.pt"
python -B scripts/peer_control.py --root "$d/val-reference" --split validation --jobs 8 --policies greedy:10 rssi-dc:10 rssi-sc:10
python -B scripts/peer_teacher_eval.py --root "$d/val-teacher" --reference "$d/val-reference" --credit "$d/credit-v2" --jobs 8
python -B scripts/peer_assess.py --root "$d/paired-validation" --reference "$d/val-reference" --split validation --jobs 8 --models "$d/credit-827/attention/final.pt" "$d/credit-827/dense/final.pt" "$d/original-long827/paper/final.pt"
foreach ($seed in 137,431) {
    python -B scripts/peer_train.py --root "$d/credit-$seed" --credit "$d/credit-v2" --kinds attention dense --epochs 16 --updates 12 --workers 8 --length 20 --period 10 --ppo-epochs 3 --lr 0.0001 --critic-lr 0.001 --reward team --seed $seed
    python -B scripts/peer_assess.py --root "$d/replica-$seed" --split validation --reference "$d/val-reference" --jobs 8 --models "$d/credit-$seed/attention/final.pt" "$d/credit-$seed/dense/final.pt"
}
python -m unittest discover -s tests -v
```

For longer sweeps, use separate assessment roots for groups of models.
Each root contains `config.json`, `source_sha256.json` and `summary.json`.
Inspect `by_seed` and each paired delta. Verify combined results against their
own model paths and reference hashes before drawing conclusions.

The extended original-policy fit changes the number and length of rollouts,
the entropy coefficient and the number of PPO passes. Treat it as a separate
optimization attempt. Only the dense/attention pair in the same arm controls
the observation, training scenes, action head, learning rates and budget.
Comparing a warm actor with an uninitialized one includes the cost of the
teacher trajectories and offline interventions.

The centralized corrected comparator uses the greedy assignment and the
trained intervention estimator at each decision. This additional control
measures whether deploying a learned correction directly would suffice. It
has global information and uses no future samples. Its estimator and the
demonstration generator use the same margin and identical weights. Seeds
137 and 431 vary actor/critic initialization, training trajectories and
optimization noise while keeping the demonstration bank fixed. Average
over training seeds within a layout before resampling layouts. Runs on the
same physical path are correlated.
