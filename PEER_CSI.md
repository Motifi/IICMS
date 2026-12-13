# Physical peer CSI development study

This opt-in study uses the physical downlink in `configs/peer_csi.json`. Keep its
engineering scenes separate from the historical paper study.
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
preserve the previous radio path.

See [the MAPPO study](PEER_MAPPO.md) for training and evaluation commands.
