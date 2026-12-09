"""Run the policy-step-matched ordinary PPO controls and report both resource budgets."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_mobile_study import read, write
from run_paper_mobile import run_cell
from scripts.report_paper_pairs import compute, panel


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("control","report"))
    p.add_argument("paired_panel",type=Path)
    p.add_argument("--ordinary-9600",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    pdir=args.paired_panel.resolve()
    reg=read(pdir/"registration.json")
    if (reg["policy_environment_steps"]!=4800 or reg["training_radio_slot_evaluations"]!=9600
            or reg["settings"]["paper_paired_group"]!=5 or reg["training_seeds"]!=[137,251]):
        raise ValueError("Expected the five-UE paired development experiment")
    control=pdir.parent/(pdir.name+"_ordinary4800")
    if args.phase=="control":
        settings=reg["settings"]|{"paper_paired_group":0}
        write(control/"registration.json",reg|dict(settings=settings,training_radio_slot_evaluations=4800,
              credit="ordinary factual team reward",primary_control="same number of actor/environment transitions"))
        def run(task):
            v,s,a=task
            run_cell(control,"dev",v,a,s,4800,settings)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run,[(v,s,a) for s in reg["training_seeds"] for v in reg["speeds"] for a in reg["actors"]]))
        return
    if args.ordinary_9600 is None:
        p.error("Report requires the ordinary 9600-step development panel")
    for actor in reg["actors"]:
        treated=panel(pdir,actor)
        for budget,refdir in ((4800,control),(9600,args.ordinary_9600)):
            reference=panel(refdir,actor)
            for e in reference.values():
                if (e["config"]["num_env_steps"]!=budget or e["config"].get("paper_paired_group",0)
                        or e["config"]["paper_peer_baseline"] or e["config"].get("paper_motion_aux",0)
                        or e["config"]["obs_frames"]!=4 or e["config"]["reward_mode"]!="team_rate"
                        or not e["config"]["paper_share_actor"] or e["config"]["gamma"]!=0):
                    raise ValueError("Invalid ordinary PPO control")
            metric="policy_steps" if budget==4800 else "training_radio_calls"
            def cost(cfg):
                calls = 2 if metric=="training_radio_calls" and cfg.get("paper_paired_group",0) else 1
                return cfg["num_env_steps"]*calls
            result,rows=compute(treated,reference,training_cost=cost)
            result.update(comparison_budget=metric,policy_steps=[4800,budget],radio_calls=[9600,budget])
            out=pdir/"comparison"/f"{actor}_{metric}"
            write(out/"summary.json",result)
            with (out/"paired.csv").open("w",newline="") as fp:
                writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(actor,metric,result["gain_mbps"],flush=True)


if __name__=="__main__":
    main()
