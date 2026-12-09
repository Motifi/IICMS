"""Compare sampled-prefix and greedy-prefix counterfactual credit on identical realized training slots."""
import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from evaluate_iicms import resolve_fixed_action
from run_mobile_study import write
from scripts.train_sequential_credit import (ANCHORS, action_menu, base_scores, branches, configure,
                                             report_features, score_profiles)


def probe(e, v, scene, net, center, w, b):
    env, obs = configure(e,scene)
    core = env.env
    anchor = resolve_fixed_action(env,ANCHORS[v])[1]
    n = env.num_agent
    peer = w[-20:]
    adapter = np.zeros_like(peer)
    enc = np.eye(9,dtype=np.float32)
    order_rng = np.random.default_rng([71104,scene])
    probe_rng = np.random.default_rng([38031,scene])
    original = core._radio.channel_pair
    pair = None
    def capture(start,end):
        nonlocal pair
        pair = original(start,end)
        return pair
    core._radio.channel_pair = capture
    for step in range(200):
        inspect = step % 20 == 19
        sequence = order_rng.permutation(n)
        menu = action_menu(core)
        ap = report_features(core)
        score = base_scores(net,center,w,b,obs,ap)
        focal = probe_rng.choice(n,2,replace=False) if inspect else ()
        args = (menu,core._candidate_ap_order(),ap,anchor,sequence,score,peer,adapter)
        greedy,_,_ = branches(*args,focal=focal)
        if inspect:
            sampled,_,_ = branches(*args,uniforms=probe_rng.random(n),focal=focal)
        obs,_,_,infos = env.step(enc[greedy[0]])
        if inspect:
            combined = np.concatenate([greedy[1:],sampled[1:],sampled[:1]])
            rates = score_profiles(core,menu,combined,pair[0][None],pair[1][None],"cuda").ravel()
            gq,sq = rates[:36].reshape(2,2,9)
            team = sum(r["inst_rate"] for r in infos)/1e6
            np.testing.assert_allclose(gq[np.arange(2),greedy[0,focal]],team,rtol=1e-9,atol=1e-7)
            np.testing.assert_allclose(sq[np.arange(2),sampled[0,focal]],rates[-1],rtol=1e-9,atol=1e-7)
            for j,u in enumerate(focal):
                # Give the sampled scorer the best greedy-side value among *all*
                # its tied maximizers. This avoids spurious disagreements on CB ties.
                tied = sq[j] >= sq[j].max()-1e-7
                transfer = gq[j,tied].max()
                yield dict(speed=v,scene=scene,step=step,ue=u,greedy_action=greedy[0,u],sampled_action=sampled[0,u],
                           factual_mbps=team,sampled_profile_mbps=rates[-1],
                           greedy_oracle_gain=gq[j].max()-team,sampled_choice_gain=transfer-team,
                           loss_from_sampled_ranking=gq[j].max()-transfer,
                           joint_optimum_compatible=int(gq[j].max()-transfer<1e-7))


def main():
    torch.set_num_threads(1)
    base = ROOT/"reports/paper-mobile/development"
    out = base/"prefix-credit-diagnostic"
    out.mkdir(exist_ok=True)
    scenes = list(range(450008,450016))
    write(out/"registration.json",dict(scenes=scenes,model_seed=137,training_slots=list(range(19,200,20)),
          focal_users=2,actor="transformer",weights="initial sequential-credit archive",speeds=[0,5,15,30],
          method="paired one-step training diagnostic; fixed greedy trajectory; privileged realized CSI used for retrospective scoring only"))
    with zipfile.ZipFile(base/"sequential-credit/policies.zip") as z, (out/"slots.csv").open("w",newline="") as stream:
        writer = None
        for v in (0,5,15,30):
            tag = f"v{v}_transformer_s137"
            e = json.loads(z.read(f"config/{tag}.json"))
            env,_ = configure(e,137)
            module = R_Actor(argparse.Namespace(**e["config"]),env.observation_space[0],env.action_space[0])
            net = torch.nn.Sequential(module.base,module.act.action_out.linear).eval()
            state = torch.load(io.BytesIO(z.read(f"actors/{tag}.pt")),weights_only=True)
            net.load_state_dict(state["model"])
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz"))) as coeff:
                w,b = coeff["weights"],coeff["bias"]
            for scene in scenes:
                for row in probe(e,v,scene,net,state["center"].numpy(),w,b):
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            print(v,flush=True)


if __name__ == "__main__":
    main()
