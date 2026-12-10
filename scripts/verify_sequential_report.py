"""Independently reconstruct the published paired statistical results from the scenario CSV."""
import csv
import json
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parents[1] / "reports/paper-mobile/sequential-confirmation"


def verify():
    freeze = json.loads((REPORT / "freeze.json").read_text())
    summaries = json.loads((REPORT / "summary.json").read_text())
    with (REPORT / "scenarios.csv").open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    speeds, seeds, scenes = [freeze[k] for k in ("speeds", "seeds", "scenarios")]
    methods = ("original", "track_mlp", "transformer", "planner", "fixed")
    grids = {}
    digests = {}
    for row in rows:
        method, speed, scene = row["method"], int(row["speed"]), int(row["scenario"])
        seed = int(row["training_seed"]) if row["training_seed"] else None
        if (method, speed, seed, scene) in grids:
            raise ValueError("Duplicate scenario record")
        assert sum(int(row[k]) for k in ("NC", *(f"{m}_L{l}" for m in ("CB", "JT") for l in (2,3,4,5)))) == 6000
        assert int(row["decision_steps"]) == 200
        assert digests.setdefault((speed,scene),row["digest"]) == row["digest"]
        grids[method,speed,seed,scene] = float(row["sum_rate_mbps"])
    arrays = {}
    for method in methods:
        arrays[method] = np.array([[[grids[method,v,None if method in ("planner","fixed") else s,i]
                                     for i in scenes] for s in seeds] for v in speeds])
    assert len(grids) == 1360 and len(digests) == 80
    assert set(summaries) == {"transformer_minus_original","transformer_minus_track_mlp",
                              "transformer_minus_planner","track_mlp_minus_planner",
                              "transformer_minus_fixed","track_mlp_minus_fixed"}
    with (REPORT/"speed-fixed-scenes.csv").open(newline="",encoding="utf8") as stream:
        fixed_rows=list(csv.DictReader(stream))
    fixed_grid={(int(r["speed"]),r["policy"],int(r["scene"])):float(r["mbps"]) for r in fixed_rows}
    assert len(fixed_rows)==len(fixed_grid)==240
    for r in fixed_rows:
        assert r["digest"]==digests[int(r["speed"]),int(r["scene"])]
    for v in speeds:
        for scene in scenes:
            np.testing.assert_allclose(fixed_grid[v,freeze["anchors"][str(v)],scene],
                                       grids["fixed",v,None,scene],rtol=0,atol=1e-8)
    with (REPORT/"sum-rate-vs-speed-six-policies-points.csv").open(newline="",encoding="utf8") as stream:
        points=list(csv.DictReader(stream))
    assert len(points)==24
    assert {(int(r["x"]),r["policy"]) for r in points} == {
        (v,m) for v in speeds for m in ("original","track_mlp","transformer","CB_L5","JT_L2","NC")}
    for row in points:
        v, method=int(row["x"]),row["policy"]
        actual=(arrays[method][speeds.index(v)].mean() if method in arrays else
                np.mean([fixed_grid[v,method,scene] for scene in scenes]))
        np.testing.assert_allclose(float(row["mean_mbps"]),actual,rtol=0,atol=1e-8)
    rng = np.random.default_rng(811)
    # Use bootstrap multiplicities and matrix products instead of advanced array indexing.
    def counts(n):
        draws = rng.integers(n, size=(10000,n))
        return np.stack([(draws == i).sum(1) for i in range(n)], axis=1) / n
    train, scenario = counts(len(seeds)), counts(len(scenes))
    weights = (train[:,:,None] * scenario[:,None,:]).reshape(10000,-1)
    def draws(values):
        return values.reshape(len(speeds),-1) @ weights.T
    def bounds(values, tail=2.5):
        return np.percentile(values,[tail,100-tail],axis=-1).T
    x=np.array(speeds)-np.mean(speeds)
    for name, report in summaries.items():
        treatment,reference=name.split("_minus_")
        a,b=arrays[treatment],arrays[reference]
        d=a-b
        mean=d.mean(axis=(1,2))
        boot=draws(d)
        adjacent=np.diff(boot,axis=0)
        slope=x/(x@x)
        expected=dict(reference_mbps=b.mean(axis=(1,2)),treatment_mbps=a.mean(axis=(1,2)),
                      gain_mbps=mean,gain_ci95=bounds(boot),gain_percent=100*mean/b.mean(axis=(1,2)),
                      gain_percent_ci95=bounds(100*boot/draws(b)),slope=slope@mean,
                      slope_ci95=bounds(slope@boot),adjacent_mbps=np.diff(mean),
                      adjacent_ci95=bounds(adjacent),adjacent_familywise_ci95=bounds(adjacent,2.5/3))
        for field,value in expected.items():
            np.testing.assert_allclose(report[field],value,rtol=1e-10,atol=1e-8,err_msg=f"{name}/{field}")
        paired = {(r["speed"],r["train_seed"],r["scenario"]):r["gain"] for r in report["paired_scenes"]}
        assert len(paired)==400
        for iv,v in enumerate(speeds):
            for it,s in enumerate(seeds):
                np.testing.assert_allclose([paired[v,s,i] for i in scenes],d[iv,it],rtol=0,atol=1e-8)
    print("Verified 1360 main trajectories, 2400 paired differences, all primary intervals and trends, "
          "24 plotted means and 80 independent fixed-policy replays.")


if __name__=="__main__":
    verify()
