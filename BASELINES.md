# Causal baselines for the physical mobile study

The registered panel contains 21 policies. Static and dynamic AP ranking each support NC and all eight cooperative actions (CB and JT at L = 2, 3, 4, 5). Each ranking also has an L = 5 RSSI controller. The remaining policy uses dynamic ranking and joint coordinate search.

All policies use the common radio environment for scheduling, beamforming, fronthaul service and JT-deduplicated delivery. Static ranking is fixed at initialization. Dynamic ranking sorts the latest arrived report's large-scale gains. For each UE the RSSI controller divides primary-AP gain by the sum of other AP gains. Ratios at or below the low threshold select JT, ratios above the high threshold select NC, and intermediate ratios select CB.

## Coordinate search

The centralized controller reads the latest arrived report's large-scale gains, applied modes, clusters and AP queue occupancy, plus configured link capacities and physical constants. Each decision starts with every UE in NC. In UE index order it evaluates each legal action with the other UEs' actions fixed and accepts a strict increase of the aggregate predicted delivered rate. It stops after an unchanged sweep or two sweeps. The maximum for 30 UEs and nine actions is 540 candidate evaluations per decision.

The surrogate assigns equal power shares across each AP's requested streams. It estimates array gain from the number of antennas left after coordination, discounts interference from CB-protecting APs, and estimates coherent or power-summed JT according to the experiment setting. It uses the physical radio's SINR-to-rate mapping and downlink fraction after pilots. Each UE receives the least stream-admission duty factor among its transmitting APs. Transport uses the least queue-adjusted capacity share across serving APs, with a cap at the offered traffic rate. A changed mode or cluster incurs a fractional service loss equal to one fronthaul latency plus processing time divided by the decision interval. These are search approximations. Evaluation uses the simulator's actual block admissions, power, precoding, queues and delivery.

## Commands

Run from the repository root with its Python environment. Repeat for speeds 0, 5, 15 and 30.

```sh
python run_registered_baselines.py calibrate --speed 0
python run_registered_baselines.py evaluate --speed 0
```

Calibration uses four threshold pairs from low = 0.5, 2 and high = 8, 32. Every pair advances to evaluation on all 20 tuning seeds 92000–92019. Independent episodes run 200 consecutive steps each. Complete trajectories are cached under a digest of configuration, source and horizon. The highest mean delivered rate is selected separately for static and dynamic ranking, breaking exact ties by lower QoS violation. Evaluation requires the frozen source and threshold record produced by the study driver. Each baseline JSON includes scenario seed, delivered Mbps, action counts, decision wall time (including action encoding), evaluated candidate count and radio diagnostics.

```sh
python -m unittest discover -s tests -p test_causal_greedy.py -v
python -m unittest discover -s tests -p test_rssi_tuning.py -v
```
