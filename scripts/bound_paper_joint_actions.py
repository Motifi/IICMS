"""Offline pathwise ceiling for all nine actions with power sharing and JT payload copies."""
from argparse import ArgumentParser, Namespace
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from run_mobile_study import read


def envelope(channel, order, capacities, power, noise, bandwidth):
    """Relax interference, allow ideal beams and fractional selection among Top-1 through Top-5."""
    users = np.arange(len(order))[:, None]
    primary_count = np.bincount(order[:, 0], minlength=len(capacities))
    streams = primary_count[order] + (order != order[:, :1])
    gain = np.sum(abs(channel[users, order])**2, axis=-1)
    rate = bandwidth / 1e6 * np.log2(1 + np.cumsum(power*gain/streams, axis=1)/noise)
    limit = np.minimum(rate, np.minimum.accumulate(capacities[order], axis=1))
    transport = capacities[primary_count > 0].sum()
    # For any nonnegative AP prices, sum of capacity charges plus each UE's
    # largest residual rate bounds every integral legal joint profile.
    prices = (np.bincount(order[:, 0], weights=limit[:, 0], minlength=len(capacities)) > capacities).astype(float)
    best = transport
    for iteration in range(36):
        residual = limit*(1-prices[order].cumsum(axis=1))
        choice = residual.argmax(1)
        surplus = residual[users[:, 0], choice]
        best = min(best, prices@capacities + np.maximum(0,surplus).sum())
        active = (np.arange(order.shape[1]) <= choice[:, None]) & (surplus[:, None] > 0)
        candidate = limit[users[:, 0], choice]
        load = np.bincount(order.ravel(), weights=(active*candidate[:, None]).ravel(), minlength=len(prices))
        prices = np.clip(prices + .45/np.sqrt(iteration+1)*(load-capacities)/capacities, 0, 1)
    return best, transport


def inspect(e, scene):
    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"] | {"seed":scene["scenario_seed"]})))
    env.reset()
    core, radio = env.env, env.env._radio
    assert initial_state_digest(env) == scene["initial_state_digest"]
    assert core.radio_model == "paper" and all(list(r)==list(range(len(r))) for r in core.joint_action_cluster_ranks)
    original = radio.channel_pair
    def capture(start, end):
        nonlocal actual
        estimate, actual = original(start,end)
        return estimate, actual
    actual = None
    radio.channel_pair = capture
    caps = radio.capacity/(1e6*radio.params.paper_xi)
    actions = np.eye(len(core.action_names))[[resolve_fixed_action(env, e["fixed_action"])[1]]*env.num_agent]
    rows = []
    for step in range(200):
        order = core._candidate_ap_order()[:, :max(map(len, core.joint_action_cluster_ranks))]
        _,_,_,infos = env.step(actions)
        rate = sum(i["inst_rate"] for i in infos)/1e6
        upper, transport = envelope(actual, order, caps, radio.power, radio.noise, radio.bandwidth)
        if not rate <= upper+1e-6 <= transport+2e-6:
            raise ValueError(f"Invalid bound at slot {step}")
        rows.append([rate, upper, transport])
    means = np.mean(rows,axis=0)
    np.testing.assert_allclose(means[0],scene["sum_rate_mbps"],rtol=1e-10)
    return dict(speed=e["config"]["ue_speed"], scenario=scene["scenario_seed"], anchor=e["fixed_action"],
                anchor_mbps=means[0],radio_transport_upper_mbps=means[1],transport_upper_mbps=means[2])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("fixed",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    rows=[]
    for v in (30,15,5,0):
        anchor="NC" if v==30 else "CB_L5"
        e=read(a.fixed/f"v{v}/{anchor}/evaluation.json")
        assert e["evaluation_phase"]=="validation" and e["evaluation_seeds"]==list(range(90500,90508))
        for scene in e["scenarios"]:
            rows.append(inspect(e,scene))
        print(v,np.mean([r["radio_transport_upper_mbps"] for r in rows if r["speed"]==v]),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
