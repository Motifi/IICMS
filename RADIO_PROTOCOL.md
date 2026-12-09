# Mobile physical downlink

All learned and baseline decisions feed the same 0.5 s slow step and 5 ms fast scheduler. The study uses 30 APs and 30 UEs in a 1 km square, 4 antennas and 0.2 W per AP, a shared 20 MHz band at 1.9 GHz, and independent 550–650 Mbps service per AP in each fronthaul direction. The AP buffer holds 0.5 s of fronthaul service. These values retain the mobile physical experiment at commit `9c5681a`. At a constant 200 Mbps offered load per UE, overflows and undelivered cached data are possible.

Each 5 ms block contains ten 35.7 µs reused pilot symbols at 0.1 W. At 290 K the receiver uses a 7 dB noise figure. Local precoding uses pilot estimates. JT waits for all required cluster CSI messages, propagation and processing, and uses an age-matched estimate of the same cluster. The main experiment enables CSI aging and prediction. All methods use the same residual AP phase error (5° standard deviation) and coherent summation of complex fields for each data stream; the alternative sums the individual AP powers for that stream in both desired signal and interference.

The block scheduler considers UEs with a common radio-ready payload prefix and usable CSI, in cyclic UE index order. The first index rotates every block across decision boundaries. A UE consumes one stream at every transmitting AP. NC/CB require a stream at the serving AP, and JT reserves the whole serving set atomically. An occupied AP skips the candidate without making a partial reservation. A CB protection request consumes no data stream. The default four-stream limit matches the four transmit antennas. Scheduling uses queue and CSI readiness known by transmission time. Beam normalization, radio service, delivery, age diagnostics and transmitted-copy counters use the admitted set. AP fronthaul can prefetch bits for subsequently unscheduled UEs. Such bits occupy buffer space until delivered or discarded. A route change preserves the ready prefix on retained APs, discards removed copies, and charges new copies to the newly joined APs.

The main resource and rate assumptions are declared scenario parameters. After subtracting explicit pilot time, 75% of the remaining resources carry downlink data, giving an effective 0.69645 payload fraction. The remaining quarter allows for other directions, control and overhead. The mapping uses a 3 dB SINR gap and a ceiling of 8 bits/s/Hz per stream to model implementation loss and a finite modulation alphabet. These are sensitivity assumptions without deployment calibration. The per-block UE service ceiling in bits is

```text
20e6 × (0.005 − 10 × 35.7e−6) × 0.75 × min(8, log2(1 + SINR / 10^0.3)).
```

Delivery is the smaller of the radio ceiling and the minimum radio-ready payload across participating APs. A JT delivery enters the UE total once and debits the delivered prefix at each transmitting AP. The main metric sums all unique delivered bits over the 200 decisions and divides by 100 s and 1e6. The older Shannon service convention uses `--rate_mapping shannon --downlink_data_fraction 1` and shares the new scheduler for matched comparisons. The gap and cap can also be changed independently.

## Verification

```sh
python -m unittest discover -s tests -p test_physical_iicms.py -v
python audit_radio_sensitivity.py --steps 200 --out analysis_outputs/radio-sensitivity/paired-100s.json
```

The sensitivity command runs fixed JT with L=2 on engineering seed 87501 at 0, 5, 15 and 30 m/s. Each case uses the same topology, fronthaul rates and complete trajectory at that speed, verified by their digest. Output includes delivered Mbps per decision, the 100 s average, peak stream count and power, peak per-step fronthaul utilization in each direction, and the maximum per-AP payload conservation residual. The artifact compares coherent combining, power addition and the earlier Shannon convention. This single-scenario comparison describes an engineering sensitivity and carries no claim about either Actor.

| Speed (m/s) | Coherent (Mbps) | Power addition (Mbps) | Paired gain (Mbps) | Coherent with earlier Shannon convention (Mbps) |
|---:|---:|---:|---:|---:|
| 0 | 786.336 | 539.699 | +246.637 | 1372.176 |
| 5 | 814.667 | 668.212 | +146.455 | 1366.108 |
| 15 | 475.721 | 432.069 | +43.651 | 845.692 |
| 30 | 339.936 | 335.404 | +4.532 | 622.152 |

Across the 12 trajectories, every block respected the four-stream rule. Peak AP power was 0.2000000924 W (complex64 normalization); the greatest DL and UL per-step service fractions were 1.0000000000000007 and 0.0027962. The largest absolute per-AP payload accounting residual was 0.000145 bits.
