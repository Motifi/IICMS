"""Compare sampled-prefix and greedy-prefix counterfactual credit on identical realized training slots."""
import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from scripts.replay_sequential_credit import archived_actor
from evaluate_iicms import resolve_fixed_action
from run_mobile_study import write
from scripts.train_sequential_credit import (ANCHORS, action_menu, base_scores, branches, configure,
                                             report_features, score_profiles)


def select_with_default(scores, default):
    best = scores.argmax(axis=-1)
    keep = scores.max(axis=-1) <= scores[np.arange(len(scores)),default]+1e-7
    return np.where(keep,default,best)


def probe(e, v, scene, net, center, w, b, *, channel_samples=False,feedback_power=False,mode_size=False,pilot_probe=False):
    env, obs = configure(e,scene)
    core = env.env
    anchor = resolve_fixed_action(env,ANCHORS[v])[1]
    n = env.num_agent
    peer = w[-20:]
    adapter = np.zeros_like(peer)
    enc = np.eye(9,dtype=np.float32)
    order_rng = np.random.default_rng([71104,scene])
    probe_rng = np.random.default_rng([38031,scene])
    channel_rng = np.random.default_rng([55607,scene])
    retention_rng = np.random.default_rng([65211,scene])
    original = core._radio.channel_pair
    pair = None
    def capture(start,end):
        nonlocal pair
        pair = original(start,end)
        return pair
    core._radio.channel_pair = capture
    previous_gain=None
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
            if channel_samples:
                from scripts.probe_paper_causal_channel_search import draw_channels
                report=core._radio_report
                if report.ready_at>core._radio.time+1e-9:
                    raise ValueError("Future report")
                chunks=[]
                conditioned=[]
                pilot_scores={key:[] for key in ("norm","vector")}
                if feedback_power:
                    from scripts.paper_feedback_channel import nc_projection_scale,apply_scale
                    params=core._radio.params
                    scale=nc_projection_scale(report,previous_gain,core.antennas_per_ap,core.slot_dt,
                                              params.paper_markov_keep,params.paper_states)
                if pilot_probe:
                    from scripts.paper_feedback_channel import condition_on_previous_pilot
                    # pair still contains the preceding completed slot at this point.
                    past_at_current_gain=pair[0]*np.sqrt(report.gain/previous_gain)[...,None]
                    params=core._radio.params
                    retention=params.paper_markov_keep+(1-params.paper_markov_keep)/params.paper_states
                for _ in range(8):
                    estimates,actual=draw_channels(report,core.antennas_per_ap,8,channel_rng)
                    if feedback_power and len(chunks)<4:
                        adjusted=apply_scale(estimates,actual,scale,report.metrics["rho2"])
                        conditioned.append(score_profiles(core,menu,greedy[1:],*adjusted,"cuda").reshape(2,9))
                    if pilot_probe and len(chunks)<4:
                        retained=retention_rng.random(estimates.shape[:-1])<retention
                        for key,values in pilot_scores.items():
                            pair_for_probe=condition_on_previous_pilot(estimates,actual,past_at_current_gain,
                                retained,report.metrics["rho2"],norm_only=key=="norm")
                            values.append(score_profiles(core,menu,greedy[1:],*pair_for_probe,"cuda").reshape(2,9))
                    chunks.append(score_profiles(core,menu,greedy[1:],estimates,actual,"cuda").reshape(2,9))
                short=select_with_default(chunks[0],greedy[0,focal])
                longer=select_with_default(np.mean(chunks[:4],axis=0),greedy[0,focal])
                hold=np.mean(chunks[4:],axis=0)
                if feedback_power:
                    informed=select_with_default(np.mean(conditioned,axis=0),greedy[0,focal])
                if pilot_probe:
                    pilot_choices={k:select_with_default(np.mean(vals,axis=0),greedy[0,focal]) for k,vals in pilot_scores.items()}
        previous_gain=core._radio_report.gain
        obs,_,_,infos = env.step(enc[greedy[0]])
        if inspect:
            combined = np.concatenate([greedy[1:],sampled[1:],sampled[:1]])
            rates = score_profiles(core,menu,combined,pair[0][None],pair[1][None],"cuda").ravel()
            gq,sq = rates[:36].reshape(2,2,9)
            team = sum(r["inst_rate"] for r in infos)/1e6
            np.testing.assert_allclose(gq[np.arange(2),greedy[0,focal]],team,rtol=1e-9,atol=1e-7)
            np.testing.assert_allclose(sq[np.arange(2),sampled[0,focal]],rates[-1],rtol=1e-9,atol=1e-7)
            for j,u in enumerate(focal):
                if pilot_probe:
                    yield dict(speed=v,scene=scene,step=step,ue=u,factual_mbps=team,
                               action_32=longer[j],marginal_gain=gq[j,longer[j]]-team,oracle_gain=gq[j].max()-team,
                               **{f"{k}_choice":choice[j] for k,choice in pilot_choices.items()},
                               **{f"{k}_gain":gq[j,choice[j]]-team for k,choice in pilot_choices.items()})
                    continue
                if mode_size:
                    default=greedy[0,u]
                    mode=np.array([m for m,_ in core.joint_actions])
                    q=gq[j]
                    old_mode=mode[default]
                    within=q[mode==old_mode].max()
                    best=q.max()
                    yield dict(speed=v,scene=scene,step=step,ue=u,factual_mbps=team,
                               default=core.action_names[default],default_mode=int(old_mode),
                               within_mode_gain=within-team,additional_mode_gain=best-within,
                               oracle_gain=best-team,optimal_modes=int(sum(np.any((q>=best-1e-7)&(mode==m)) for m in (0,1,2))),
                               joint_ties=int(np.sum(q>=best-1e-7)),all_cb_equivalent=int(np.ptp(q[mode==1])<=1e-7),
                               best_JT=q[mode==0].max()-team,best_CB=q[mode==1].max()-team,best_NC=q[mode==2].max()-team)
                    continue
                if feedback_power:
                    yield dict(speed=v,scene=scene,step=step,ue=u,factual_mbps=team,
                               changed_links=int(np.count_nonzero(scale!=1)),default=greedy[0,u],
                               marginal_choice=longer[j],feedback_choice=informed[j],
                               marginal_gain=gq[j,longer[j]]-team,feedback_gain=gq[j,informed[j]]-team,
                               gain_difference=gq[j,informed[j]]-gq[j,longer[j]])
                    continue
                if channel_samples:
                    default=greedy[0,u]
                    yield dict(speed=v,scene=scene,step=step,ue=u,factual_mbps=team,
                               action=default,action_8=short[j],action_32=longer[j],
                               realized_gain_8=gq[j,short[j]]-team,realized_gain_32=gq[j,longer[j]]-team,
                               validation_gain_8=hold[j,short[j]]-hold[j,default],
                               validation_gain_32=hold[j,longer[j]]-hold[j,default],
                               oracle_gain=gq[j].max()-team)
                    continue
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel-samples",action="store_true")
    parser.add_argument("--feedback-power",action="store_true",
                        help="compare unconditional 32 draws with conditional per-link power from the previous NC projection")
    parser.add_argument("--mode-size",action="store_true",help="decompose focal realized oracle gains by mode and size")
    parser.add_argument("--previous-pilot",action="store_true",help="offline privilege ablation using the previous completed AP-local pilot")
    args=parser.parse_args()
    if args.previous_pilot and (args.mode_size or args.feedback_power):
        parser.error("Select one information intervention")
    if args.mode_size and (args.channel_samples or args.feedback_power):
        parser.error("Mode/size attribution uses the realized-channel diagnostic only")
    if args.feedback_power or args.previous_pilot:
        args.channel_samples=True
    base = ROOT/"reports/paper-mobile/development"
    out = base/("prefix-channel-sampling" if args.channel_samples else "prefix-credit-diagnostic")
    if args.mode_size:
        out=base/"mode-size-headroom"
    if args.feedback_power:
        out=base/"nc-feedback-projection"
    if args.previous_pilot:
        out=base/"offline-previous-pilot"
    out.mkdir(exist_ok=True)
    scenes = list(range(450008,450016))
    write(out/"registration.json",dict(scenes=scenes,model_seed=137,training_slots=list(range(19,200,20)),
          focal_users=2,actor="transformer",weights="initial sequential-credit archive",speeds=[0,5,15,30],
          mode_size_decomposition=args.mode_size,condition_on_nc_projection=args.feedback_power,independent_draw_blocks=8 if args.channel_samples else 0,draws_per_block=8,selection_draws=[8,32],held_draws=32,
          previous_local_pilot=args.previous_pilot,
          method="paired one-step training diagnostic; fixed greedy trajectory; realized CSI used for retrospective scoring only; previous-pilot arm additionally sees the preceding AP-local pilot outside current policy observations"))
    with zipfile.ZipFile(base/"sequential-credit/policies.zip") as z, (out/"slots.csv").open("w",newline="") as stream:
        writer = None
        for v in (0,5,15,30):
            e,net,center,_=archived_actor(z,v,137,"transformer",initial=True)
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz"))) as coeff:
                w,b = coeff["weights"],coeff["bias"]
            for scene in scenes:
                for row in probe(e,v,scene,net,center,w,b,channel_samples=args.channel_samples,feedback_power=args.feedback_power,mode_size=args.mode_size,pilot_probe=args.previous_pilot):
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            print(v,flush=True)


if __name__ == "__main__":
    main()
