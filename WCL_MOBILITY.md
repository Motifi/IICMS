# Coordinating mobile users from delayed reports and reused pilots

This study asks how much **unique delivered downlink traffic** can be recovered when a
coordination request changes interference, AP load and the cost of delivering duplicate
data. The earlier [IICMS article](https://doi.org/10.1109/LWC.2025.3581851) assumes
perfect CSI and sufficient pilots. Its numerical results and this experiment have
different physical assumptions. The main control is the [previous mobility
study](PEER_MOTION.md) replayed on the same new realizations as every other method.
See the [reproduction steps](WCL_RUN.md) for setup, controls, validation and
independent testing.

## Decision and information sets

The [physical configuration](configs/peer_csi.json) uses 30 moving UEs, 30 APs with
four antennas and four simultaneous streams each, 20 MHz at 1.9 GHz, 0.2 W per AP,
10 reused pilot symbols, and random waypoint motion. An action lasts 100 ms. The AP
ranking refreshes from the latest arrived gain report every 10 ms within that window.
Four 2.5 ms blocks share one radio step. Fading is sampled at the pilot endpoint and
at the data midpoint 1.0715 ms later. A midpoint represents the entire data portion
of its block. Each user offers up to 80 Mbps and has a 2–20 Mbps diagnostic target.

The [peer exchange](PEER_CSI.md) accounts for payload, control, serialization,
latency, overlap between requests, finite buffers and the per-AP stream limit.
The main independent uplink and downlink service rates are each 70–130 Mbps per AP.
They share the same sampled capacity value and have separate budgets. The slow
controller receives arrived positions, link gains and telemetry. Its policy is
centralized, with a shared user map. It cannot read the future waypoint, true
velocity, unreported channel, future pilot or instantaneous queue. The simulation
assumes accurate arrived slow measurements with the existing fixed telemetry size.
It does not implement a measurement codec for every field.

* JT sends the same payload to every selected AP. All copies consume resources and
  the UE can receive the common ready prefix once. Its beam uses a compatible
  exchanged snapshot.
* CB sends payload only to the primary and asks other sites to protect the UE.
  Bilateral reporting and a maximum of two accepted CB requests per site constrain
  the selective leakage rule.
* NC sends payload to the primary without a CB request. APs can still manage their
  own co-scheduled streams.

Local prediction precedes 16-bit I/Q quantization of peer CSI. Pilot group
membership stays fixed, with user indices modulo ten. All nine physical requests
remain available in the environment. The fast student uses six candidates,
JT-L2, JT-L3, CB-L2, CB-L3, CB-L5 and NC. The alternative nine-way actors keep
their original action heads. This restriction is part of the student method.

## Linear prediction with pilot reuse

For a pilot group $G$ at AP $a$, write $D_a=\sum_{j\in G}\beta_{ja}+\nu$,
where $\nu$ is despread pilot noise power. The AP stores the most recent noisy
pilot vectors, each standardized by its own measured $\sqrt{D_a}$. Under locally
constant gains, independent users and isotropic scattering, let
$R_j(t)=J_0(2\pi f_{D,j}t)$, $T=2.5$ ms and $\delta=1.0715$ ms. For lags
$u,v=0,\ldots,H-1$, form

$$
C_{uv}=\frac{\sum_{j\in G}\beta_{ja} R_j((u-v)T)+\nu\,\mathbf 1_{u=v}}{D_a},
\qquad [r_k]_u=R_k(uT+\delta).
$$

The normalized coefficients solve $Cw_k=r_k$. With the latest-first observations
$z$, the local channel estimate is $\hat h_{ka}=\beta_{ka}w_k^H z/\sqrt{D_a}$.
All users in a group reuse one matrix solve with multiple right-hand sides. For
the unregularized stationary reference with nonsingular $C$, the excess MSE per
antenna of another normalized filter $b$ is

$$
\operatorname{MSE}(b)-\operatorname{MSE}(w_k)
=\frac{\beta_{ka}^2}{D_a}(b-w_k)^H C(b-w_k).
$$

This follows by expanding the quadratic risk and using $Cw_k=r_k$. It gives a
specific reason to model the other pilot users' spectra, even with the desired
user's speed already known. It does not guarantee higher rate under changing
gains, estimated Doppler, stale reports, interference, or approximate regularization.
[Channel aging and prediction](https://arxiv.org/abs/1305.6151) and
[aging under pilot contamination](https://arxiv.org/abs/2008.10827) have prior
literature. The empirical question concerns their interaction with mode selection
and delivered traffic.

`scripts/wcl_predict.py` uses angular quadrature independent of the simulated
scatterers. The history grows in powers of two up to the configured tap count.
A noise-fraction floor of 0.001 conditions the solve. The common-spectrum fast
path uses a ten-entry noise grid and cached filters. Before a displacement is
available, only the current pilot is used. A stale peer forecast ages from its
first predicted midpoint. No newer local pilot is inserted into that snapshot.

`scripts/wcl_heterogeneous.py` also supports an adaptive rule. It estimates each
speed from the median of the last five arrived displacements divided by their
respective intervals, quantized to 0.25 m/s. If the middle 80% span at most one
code, it sends one common octet. Otherwise it sends a 30-octet vector. Both incur
a 16-byte header per AP whenever they change. APs wait for message delivery. On
the mixed path they refresh the local coefficients during startup, on speed
changes, then every 100 ms using the most recent pilot-time gains. The
`individual-exact` control uses unbinned noise fractions and the desired user's
spectrum for the whole group. It shares the velocity vector, loading, taps and
refresh interval with the mixture rule.

## Pilot-only calibration under bandwidth mismatch

The measured displacement can underestimate the Doppler bandwidth. A long
filter with deep spectral nulls then amplifies unexpected components. On the
common-speed path only, each AP validates nine candidate bandwidths around
the reported value in 0.25 m/s increments from −1 to +1 m/s. It uses the
latest 40 received pilots every 100 ms or on a new report. For each of the
latest eight observations it predicts that observation from its preceding
32 standardized pilots. The prediction target is the noisy pilot sum, so
the one-step shifted correlation is scaled by the local signal fraction
$1-\nu/D_a$. The squared prediction errors are weighted by the signal
fraction and summed over the local antennas, pilot groups and eight samples.
The minimum replaces the reported value only if the score falls by more
than 3%. This local adjustment adds no feedback messages. Peers retain
the reported speed for stale-snapshot extrapolation. The mixed spectrum
solver uses the signaled per-user vector without this scalar adjustment.

On the matrix path the simulator retains the slow gains and estimation-error
statistics for a snapshot. Its 496-byte control packet carries 30 × 4 complex
coefficients with 16 bits per real component and a 16-byte header. The model
assumes slow statistics are available at participating sites. A calibration
index takes four bits and can be represented in the header when needed.
There is no separate packet-level implementation of the error field. The
`no-peer-variance` sensitivity sets all remote JT error contributions to
zero, including the site's own JT contribution, and retains local error
for single-site streams. The original one-pilot baseline uses the known
sampled angular spectrum for its aging multiplier. The learned controller
has no such input.

This is a fixed, limited correction range. It does not model arbitrary
scattering laws. The separate offset experiment deliberately sets the
physical Doppler bandwidth 1 m/s above that implied by the motion reports
at two nominal speeds. The layouts, 31541000–31541009, are an addition
to the first stage record following a development-only sensitivity test.
The stress experiment changes the number of waves to 96, scales each
user's speed on a permuted grid from 75% to 125% of the nominal speed,
and uses the 45–95 Mbps panel. Absolute differences across these panels
cannot identify any one of those changes.
A development-only 96-wave check covers twelve signed offsets of magnitude
0.08–0.93 m/s off the filter grid. A conservative control always expands the
reported speed by 1 m/s. Its bandwidth happens to be exact on the positive
offset experiment, a favorable case for that control.

## Beam directions and branch power

At each slow decision the controller computes the scale

$$
d_j=\sigma^2/P+\sum_a\beta_{ja}-0.9\max_a\beta_{ja}.
$$

It sends $30$ signed 16-bit log-scale values in units of $1/256$ of a base-two
logarithm and a 16-byte header to each AP. This totals 0.1824 Mbps over 30 APs at
ten updates per second. Denote the decoded scale by $\tilde d_j$ and
its inverse leakage weight by $\pi_j=1/\tilde d_j$.
The initial interval before reception falls back to the native beam and equal power.
The active local set $\mathcal V$ comprises co-scheduled users and accepted CB
requests for the selective rule. The all-user alternative uses all 30
local channel estimates. The clustered JT solve uses estimates for all users from the selected
sites in the common quantized snapshot. For the relevant channel vectors,

$$
v_k=\left(0.25I+\sum_{j\in\mathcal V}\pi_j\hat h_j\hat h_j^H\right)^{-1}\hat h_k .
$$

The direction maximizes a regularized signal-to-weighted-leakage Rayleigh quotient
before branch normalization. Adding the desired rank-one term only rescales the
solution by a positive scalar. Unit-normalize each serving branch to $u_{ka}$.
For error proxy $e_{kb}$ per antenna and $M=4$, define

$$
s_{ka}=\left(
\frac{|\hat h_{ka}^H u_{ka}|^2/M}
{\sum_{b\in\mathcal S_k}(\|\hat h_{kb}\|^2/M+e_{kb})+0.4 \tilde d_k}
\right)^{1.5},\qquad
p_{ka}=P\frac{s_{ka}}{\sum_{i:a\in\mathcal S_i}s_{ia}} .
$$

Positive scores yield the maximizer of $\sum_k s_{ka}\log p_{ka}$ under the AP
budget by the Lagrange multiplier condition. Zero scores get zero share unless
the entire site has zero mass, when the rule falls back to equal shares. The
scores and fixed constants are engineering choices screened on development data.
Neither branch projection nor this separable allocation proves global optimality
of delivered sum rate. `scripts/wcl_beams.py` also includes ordinary local and
partial MMSE-style controls, all-user leakage, equal and fractional power, and
the original radio path. The local MMSE control retains the native joint JT
solver. It is distinct from [team MMSE](https://arxiv.org/abs/2104.15027).
Prior [distributed precoding under fronthaul delay](https://arxiv.org/abs/2404.12786)
also exploits timely local CSI. The comparison here does not reproduce
that algorithm or establish superiority over it.

**When can a CB request be suppressed?** Consider the all-user leakage
alternative with a received price vector. Conditional on the scheduled
streams, channel snapshots and current powers, the leakage matrix no longer
contains a CB mask. At a fixed AP ranking, changing CB to NC preserves the
single payload destination. Thus the directions and the projected power
rule are identical at that fixed state. In the requested exchange graph
the removed CB star can only delete edges. Overlap with a JT clique or
another CB star may leave some edges in place. This observation also holds
for the all-user local MMSE control, but fails for selective protection.

The optional `suppress_cb` postprocessor implements this restriction at
the controller before the environment sees the request. When active, the
executed action space contains JT and NC, and the stored CB fraction must
be zero. It cannot be used with selective beams. It does **not** imply
trajectory-wise dominance. The first control packet might still be in
flight, and changing an edge can change serialization deadlines, stream
eligibility, queues and future actions. Comparisons rerun the whole physical
trajectory with the restricted requests and account for those effects.

## From paired interventions to a single graph pass

The data generator forks a training environment immediately before a decision.
One branch follows a randomized background policy. The other changes one UE or
two contenders for a common candidate site. Both retain the same past, mobility,
noise and scatterers. No fork enters deployment. The response model predicts the
next 100 ms of unique delivery per UE from the arrived report and a candidate
joint request. Its 126 features include slow fading, pilot collision, nominal
beam pressure, fronthaul demand, expected active sites, mode, cluster size and
previous service. These approximations are features. All outcomes come from the
full simulator.

For branches $A,B$ let $\epsilon_i^a$ be predicted minus delivered Mbps and
$z_i=\epsilon_i^B-\epsilon_i^A$. The loss per example is

$$
\left[\frac{1}{2K}\sum_{i,a}(\epsilon_i^a)^2+
0.25\left(\sum_i z_i\right)^2 + \frac{2}{K}\sum_i z_i^2\right]/400.
$$

The ordinary regression ablation removes the two difference penalties while
retaining both branches. For any two potential deliveries on matched randomness,
the variance of their difference is the sum of their variances minus twice their
covariance. The diagnostic measures that covariance at fixed histories for
resampled future pilot noise and oscillator phases. Positive covariance need not
hold for every possible intervention.

**What the paired loss measures.** Fix the reported state and a proposed
replacement. Let $Y$ be its realized change in unique delivery, $\Delta$ the
conditional mean of $Y$, and $h$ the predicted change. For this binary
choice the conditional regret satisfies

$$
0 \le [\Delta]_+ - \Delta\,\mathbf 1\{h>0\}
\le |h-\Delta|.
$$

On the correct side of zero the regret vanishes. On the other side the
absolute error is at least $|\Delta|$. The expected regret is thus at most
$\sqrt{\mathbb E[(h-Y)^2]-\mathbb E[\operatorname{Var}(Y\mid X)]}$,
where $X$ includes the information used to score both requests. This follows
from conditional mean orthogonality and Cauchy–Schwarz for a fixed predictor
evaluated on new samples. The paired system loss targets the first term
inside this square root. The same pointwise inequality with $Y$ replacing
$\Delta$ permits a diagnostic against a hindsight choice between the two
*realized* outcomes. That diagnostic includes irreducible noise.

For a fixed finite candidate set containing a reference request, let $d(a)$
and $h(a)$ denote the true expected and predicted changes relative to that
reference. Any returned candidate $b$ satisfies

$$
\max_a d(a)-d(b)\ \le\
2\max_a |h(a)-d(a)|+\max_a h(a)-h(b).
$$

Insert the predicted scores at the true best candidate and at $b$ to
obtain the inequality. The last gap contains both search and imitation
errors if the student is deployed. Neither the uniform error nor that gap
is controlled by mean binary training error alone. The on-policy experiment
is therefore necessary, especially under a new propagation profile.

The offline teacher initializes JT-L2 when the secondary has no primary demand
and CB-L2 otherwise. For each of three rounds it evaluates single-user
replacements, ranks the best positive changes and rescores joint prefixes,
including the zero-change option. Each accepted prefix weakly improves the
predicted total. Actual throughput can decrease. The teacher also evaluates
unilateral regrets at the final joint request. It never queries true future
delivery during this search.

The graph student passes one message to and from each of five candidate APs
per UE. The AP sums incident messages and excludes the recipient's own contribution
on the return edge. A shared head emits the six logits. The dense student receives
the same initial features, supervision, data and training budget. The two students
have 22,438 and 22,950 parameters. Supervision combines the teacher's chosen action
and a soft distribution from its unilateral rate differences. Both models export
NumPy inference with CPU-versus-training-runtime checks. Only the student is
needed for a direct action. Existing work also uses [graphs for AP
selection](https://arxiv.org/abs/2602.17954). Graph structure alone is not a
novelty claim. There is also prior [counterfactual graph power
control](https://arxiv.org/abs/2002.07631). Here the prediction target
is the measured change in unique end-user traffic after a discrete mode
replacement with finite queues, copy costs and pilot reuse.

The final graph and dense students use a small switching penalty chosen on
development layouts. Let $z_{ku}$ be the score of label $u$ for UE $k$,
and $g(u)$ its executed action after the CB mapping. At the first decision,
apply $g$ to the highest-scoring label. At later decisions return

$$
a_{kt}=g\left(\arg\max_u\{z_{ku}+0.3\,\mathbf 1[g(u)=a_{k,t-1}]\}\right).
$$

The three deployed student actions are JT-L2, JT-L3 and NC. The best
label within each equivalence class determines its score. A switch of
cluster size counts even when the mode is unchanged. The score bonus
does not pin AP identities or prevent a change in the ranking. Its
units are logits. It adds no term to measured delivery. The raw graph
ablation keeps the projection but sets the bonus to zero. The separate
CB-enabled graph uses the original six labels and no bonus.

The AP messages are internal to a controller with the arrived reports.
They require no new radio packets. With distinct gain ranks, permuting AP
identities relabels only the scatter and gather indices. Relabeling users
while retaining the co-pilot partition permutes the per-user outputs.
This follows from summation at each AP, subtraction of the recipient's
message and a shared head ordered by rank. Floating point reduction order
can still change almost tied decisions. Swapping user labels without
preserving the pilot partition can change interference and is outside
this statement.

## Evaluation boundaries

The [stage record](configs/wcl_stages.json) fixes disjoint training, development,
validation, confirmation and stress layouts. Existing studies remain retired.
Each final seed is included without checkpoint shopping. The 1,024 training
layouts give 24,576 paired decisions. A separate 128 layouts give 3,072 diagnostic
pairs. The paired MAPPO adaptations start from prior trained weights and receive
the same 49,152 simulated decision windows per model on the same training layouts.
Historical training, architectures and optimization costs differ. Only the
additional physical sampling budget is matched.

The primary outcome is a time average over 100 s followed by averaging over
layouts and training seeds, then equal weighting of the five speeds. The UE P05
is the fifth percentile of the 30 individual trajectory-average rates. Target
attainment counts UE-by-10 ms observations. Switching counts changes of the
requested mode or cluster size across consecutive 100 ms decisions. Discarded
bits include invalidated or refused copies. They are not a packet loss rate.

The three primary controls are the previous final ST, the original greedy
rule and a paired ST with a 192-tap common predictor. All three retain
the original beams, power rule and nine available requests. The paired
ST has a different training history from the previous ST. Validation
therefore also evaluates the previous ST itself with the same 192-tap
predictor. The matched greedy, adapted ST, adapted MLP and dense student
use the same pilot predictor, exposure messages, spatial solver, power
rule and CB suppression as the selected graph. Their differences include
the controller and any controller-specific action restrictions.

The default deployment retains 64 pilots per group. The additional
`graph-long` and `st-long` configurations change only the deployed
predictor to 192 pilots. The student features retain the training-time
64-tap feature convention in both cases. These comparisons measure the
effect of a longer radio filter without updating an actor. The matched
ST and graph contrasts at each length appear separately in `history.csv`.
The dynamic RSSI control runs its original decision rule before the same
all-user CB projection. The selective fixed CB control retains CB messages.

The physical training samples and teacher labels use 64 taps, a common
speed estimate, selective leakage and no CB suppression. Both the new
students and the adapted MAPPO controls transfer to the deployed radio
without further fitting. The fixed candidate set and projection are
therefore part of a deployment policy. They cannot establish that a
learned three-way mode selector beats every nine-action alternative.
For the selective radio the student also has a direct three-mode validation
run. See the full [validation](configs/wcl_validation.json) and
[confirmation](configs/wcl_design.json) recipes.

The bootstrap resamples layout and seed indices separately with shared weights
across methods and speeds. Deterministic rules have one run per realization.
The primary three equal-speed mean contrasts and the fifteen speed-specific
contrasts use separate one-sided Bonferroni lower bounds. Additional comparisons
include all-control bounds, an independent-training-seed sensitivity and marginal
intervals for tail performance and fronthaul costs. Retention is the ratio of
mean rates, recomputed inside each draw. Its area uses trapezoidal integration
on the actual speed grid. Three training seeds limit inference on optimization
variability. Receiver assumptions, the finite-wave propagation law and the
simulated deployment limit external validity.

Additional robustness summaries include the worst difference over all
available pairs of training seeds and the smallest difference after omitting
any one layout. The exact one-sided sign tail excludes ties and treats layouts
as the units, conditional on the fitted agents. It is descriptive. The two
retention diagnostics share a separate Bonferroni correction over all controls
and both endpoints. An improvement in absolute throughput need not improve
relative retention or the lower tail of user rates.

### Matched decomposition

Four greedy configurations form a two-factor comparison. Let $A$ denote
the original rule and radio, $B$ the same rule with 64-tap calibrated
prediction, $C$ the original one-pilot estimate with the full radio package,
and $D$ both changes. The package includes all-user directions, projected
power and CB suppression. Denote the final graph with both changes by $E$.
All five use complete reruns on identical external realizations. The contrast
$D-C-B+A$ measures the interaction. The decomposition

$$
E-A=\tfrac12[(B-A)+(D-C)]+\tfrac12[(C-A)+(D-B)]+(E-D)
$$

averages the two orders for the first two interventions. The final term
always changes the controller last. It includes the deployed action set
and score bonus. This identity applies to a level or a paired resample.
The interaction is already shared across the first two terms. Adding it
again would double count it. The diagnostic table `factorial.csv` reports
these terms and the individual paths with marginal intervals. This
decomposition does not isolate the effect of graph edges. For that,
compare the matched graph and dense students directly.
