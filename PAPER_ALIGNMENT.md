# Alignment with the supplied IICMS letter

Source: *Intelligent Interference Coordination Modes Selection for Clustered Cell-Free Networks*, supplied five-page tracked-changes PDF, SHA-256 `5f916d4c124f40c442bcf33c91f9e425273fb30bfd1942464004e2d414b0af84`. The source gives its simulation parameters in Section IV on page 4. This note records the meaning and limits of a paper-reference comparison. Each run's serialized configuration records the actual numeric choices.

| Source | Paper specification | Comparison interpretation |
|---|---|---|
| Section II, Eq. (1)–(2) | Three-slope path loss, shadowing, and a finite-state Markov small-scale channel. TDD and shared time-frequency resources. | The state count, transition probabilities, path-loss constants and shadow-field parameters require implementation choices. Perfect CSI and sufficient pilots are explicit paper assumptions (conclusion, p. 5). Mobile trajectories, nonzero CSI age, and a multi-frame encoder are experimental extensions. |
| Eq. (3)–(5) | Eq. (3) writes one unit-power data symbol per UE. Eq. (5) sums squared per-AP received magnitudes for both desired and interfering streams. | Follow the printed SINR in Eq. (5). A coherent amplitude sum inferred from the shared-symbol signal in Eq. (3) would give a different numerator and denominator. Report the choice. The rate is bandwidth times Shannon spectral efficiency. |
| Eq. (6)–(14) | NC uses local MRT. CB serves from a primary AP and suppresses leakage within the cooperating cluster by SLNR. JT serves from all cooperating APs and applies SLNR in a stacked antenna space of dimension four times L. | Rank APs by large-scale gain, use NC or CB/JT with L in 2–5. Each transmitting AP offers an equal power allowance to every stream. For JT, one common scale preserves the stacked SLNR direction and can leave power unused on some APs. The allocation convention, bandwidth and AP power budget are assumptions. The manuscript gives neither a numerical noise figure nor a stream-admission rule. |
| Eq. (15)–(16) | AP load is the sum of UE rates on its serving links, bounded by capacity divided by overhead factor xi, with xi at least one. The objective is the sum of UE rates subject to per-UE QoS and valid actions. | JT consumes one copy of the same UE rate at each serving AP. The objective counts each UE rate once. The paper gives a constrained objective and leaves the handling of infeasible actions open. |
| Eq. (18)–(20) | Eq. (18) calls the link variable a quality measure. The observation prose on p. 4 calls it distance. Each UE sees the local AP values and connected loads, plus its own rate. Each action selects one mode. | Use distance for Eq. (19), and use large-scale gain for membership ranking. The original MLP sees the current frame. AP identities permit temporal matching in the mobility extension. The manuscript proceeds from Eq. (16) to (18) without a numbered (17). |
| Eq. (21)–(23) | Individual reward gates the difference between total throughput and the weighted own rate on own QoS satisfaction. Each overloaded serving AP adds a separate penalty. | The helper uses Mbps throughout, includes equality for QoS, and counts strictly above-limit APs. See the two rate interpretations below. |
| Section IV | Uniform AP and UE placement in a 1 km square, 30 APs, 30 single-antenna UEs, 4 antennas per AP. AP capacities in 50–200 Mbps and individual UE requirements in 2–20 Mbps. Maximum cooperating size 5. | Drawing capacities and requirements independently and uniformly within those intervals is a reproducibility choice. Section IV specifies uniform spatial placement but does not give a minimum AP separation. |
| Section III, Algorithm 1 and Section IV | Centralized training and decentralized execution, individual policies, two 32-neuron ReLU hidden layers for actor and critic, categorical softmax actor output and linear critic output. | A categorical joint head reproduces the nine legal decisions. The action enumeration, optimizer settings, reward weights and training seed panels must be recorded. The paper leaves the detailed encoding of the output distribution open. |

## Numeric implementation assumptions

The paper driver uses 20 MHz bandwidth, a 0.2 W AP budget and no minimum inter-AP spacing. Local defaults set xi = 1, phi1 = 0.5 and phi2 = 1 in Mbps-equivalent units. Each small-scale link uses a 16-state complex Gaussian codebook, holds the current state with probability 0.9, and otherwise draws uniformly from all 16 states. The resulting probability of remaining in the same state is 0.90625. The mobility extension uses a 1 ms CSI age for moving UEs and zero age at rest, with 0.5 s between decisions. Comparisons across policies must use the same channel, aging, power, and service assumptions at each speed.

## Reward and feasibility conventions

Let the binary matrix S have one row per UE and one column per AP. The per-AP payload load for UE rate vector r is S-transpose times r. The per-UE system contribution is counted once in the sum of r. In the literal reading of Eqs. (15), (21)–(23), the same rate vector determines the objective, QoS indicators, and overload indicators. For UE k the printed equation is

```text
rwd[k] = 1[r[k] >= req[k]] * (sum(r) - phi1 * r[k])
         - phi2 * sum_m S[k,m] * 1[load[m] > C[m]/xi[m]]
```

The `paper_reward` helper implements this formula when given one rate vector. The registered mobile comparison estimates raw Shannon rates, then projects them onto per-AP budgets. The objective and QoS use feasible delivered rates. The overload penalty uses attempted loads computed before the projection. This modeling choice preserves an overload learning signal when enforcing feasible delivery. Callers select it explicitly with the `attempted_rates_mbps` keyword. The count of overloaded APs has no rate units, so the chosen numerical penalty weight depends on the rate unit used for the first term. Values for xi, phi1 and phi2, power and noise, and the concrete Markov law do not appear numerically in the source.

The main comparative metric averages the sum of delivered UE rates over the registered trajectory. Each AP's accounting of a JT copy is distinct from this metric. Figure 4 in the manuscript discusses average summed rate per AP, while Figure 5 plots system sum rate against mean backhaul capacity. A mobility-speed sweep and confidence intervals across paired trajectories measure an extension of the paper.

Run the algebra checks with `python -m unittest discover -s tests -p test_paper_reward.py -v`. They exercise a UE pair served by the same AP, a JT UE charged at multiple APs, QoS equality, capacity equality, strictly overloaded links, and the choice of attempted versus feasible rates.
## Four-stream sensitivity for the paper channel

The paper comparison permits all requested streams in a decision slot. In a separate replay of eight paired development scenes at each speed (90500–90507), the calibrated fixed policy used at most four streams per AP at rest. For 5, 15 and 30 m/s, 1.53%, 1.83% and 1.67% of AP-slot observations respectively exceeded four, with peaks of ten. At least one AP exceeded four on 38.81%, 47.06% and 42.94% of those decisions.

The sensitivity replay subdivides each 0.5 s decision into 100 equal intervals with a common channel estimate and realization. Cyclic admission reserves a stream at every serving AP of an admitted UE. Each distinct admitted set receives fresh paper precoders, power normalization and per-AP payload settlement. The scalar system rate counts each JT payload once. Fixed actions remove dependence of subsequent decisions on the alternative delivered rates.

| Speed (m/s) | Calibrated fixed policy | Original Mbps | Four-stream Mbps | JT-L2 original Mbps | JT-L2 four-stream Mbps |
|---:|---|---:|---:|---:|---:|
| 0 | CB-L5 | 1625.18 | 1625.18 | 982.26 | 982.69 |
| 5 | CB-L5 | 1341.77 | 1342.19 | 858.16 | 863.84 |
| 15 | CB-L5 | 1127.69 | 1128.67 | 795.54 | 809.32 |
| 30 | NC | 896.95 | 897.35 | 644.14 | 661.46 |

The accepted UE fraction at 30 m/s was 97.6% for NC and 85.3% for JT-L2. Throughput can increase when pruning streams changes interference and power allocation. This experiment measures fixed-action policies on the paper radio. The queueing, control serialization and fast fading of the physical-block experiment have their own protocol in RADIO_PROTOCOL.md.

```powershell
.\.venv\Scripts\python.exe scripts/audit_paper_stream_limit.py
```
