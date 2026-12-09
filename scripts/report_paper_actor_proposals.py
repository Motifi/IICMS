"""Verify the joint proposal panel and report paired scenario contrasts."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_actor_attribution import STAGES
from scripts.report_paper_pairs import panel,compute
from run_mobile_study import read,write


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    reg=read(a.run/"registration.json")
    with (a.run/"proposals.csv").open() as f:
        rows=list(csv.DictReader(f))
    data={(r["method"],int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r for r in rows}
    if len(data)!=192 or len(rows)!=192:
        raise ValueError("Expected three complete panels of 64 records")
    methods={}
    for name,actor in (("tf","transformer"),("mlp","track_mlp"),("prior","transformer")):
        cells=panel(ROOT/reg["config"]["panel"],actor)
        for (v,s),e in cells.items():
            scenes=[]
            for original in e["scenarios"]:
                sid=original["scenario_seed"]
                r=data[name,v,s,sid]
                if (original["initial_state_digest"]!=r["digest"] or int(r["decisions"])!=200
                    or int(r["joint_candidates"])!=8):
                    raise ValueError("Mismatched physical trajectory or search budget")
                if name=="prior" and r["rate_mbps"]!=data[name,v,137,sid]["rate_mbps"]:
                    raise ValueError("Physical proposer must be independent of the training seed")
                scenes.append(original | {"sum_rate_mbps":float(r["rate_mbps"])})
            cells[v,s]=e | {"scenarios":scenes,"sum_rate_mbps":sum(t["sum_rate_mbps"] for t in scenes)/len(scenes)}
        methods[name]=cells
    methods["paper"]=panel(STAGES["independent_original"]["panel"],"original")
    controls={}
    for (v,s),cell in methods["tf"].items():
        speed=str(int(v))
        fixed=read(ROOT/"analysis_outputs/paper_mobile/fixed_dev_ff8d8a0"/f"v{speed}"/reg["anchors"][speed]/"evaluation.json")
        # The fixed policy is deterministic given the scene and has no fitted training seed.
        controls[v,s]=cell | {k:fixed[k] for k in ("horizon","objective_seconds","evaluation_phase",
                "evaluation_seeds","evaluation_protocol","scenarios","sum_rate_mbps")}
    methods["fixed"]=controls
    results={name:compute(methods["tf"],methods[name])[0] for name in ("mlp","prior","paper","fixed")}
    write(a.out/"paired.json",results)
    for name in ("registration.json","proposals.csv"):
        (a.out/name).write_bytes((a.run/name).read_bytes())
    lines=["# 八个联合动作候选的因果比较","",
           "每个速度使用两个训练种子和八个配对开发场景。三种方法共用锚点、六组采样均匀数和八对合成信道。"
           "每个决策步重建当时的 Top-L 排名，并核对环境执行的模式、服务 AP 和保护 AP。"
           "均值和区间按训练种子与场景配对计算。","","|速度 m/s|Transformer Mbps|相对匹配 MLP，Mbps [95% 区间]|相对纯速率先验，Mbps [95% 区间]|相对论文 MAPPO，Mbps [95% 区间]|",
           "|---:|---:|---:|---:|---:|"]
    for i,v in enumerate(results["mlp"]["speeds"]):
        cells=[str(v),f'{results["mlp"]["treatment_mbps"][i]:.2f}']
        for name in ("mlp","prior","paper"):
            r=results[name]
            lo,hi=r["gain_ci95"][i]
            cells.append(f'{r["gain_mbps"][i]:+.2f} [{lo:.2f}, {hi:.2f}]')
        lines.append("|"+"|".join(cells)+"|")
    lines.extend(["","相对差、整体斜率、相邻差与同时区间见 [paired.json](paired.json)。"
                  "每轨 200 步的实际交付率、首选锚点比例和耗时见 [proposals.csv](proposals.csv)。"
                  "纯先验策略的轨迹在两个训练种子间复用，配对重抽样保留这项依赖。"])
    (a.out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    for name,r in results.items():
        print(name,r["gain_mbps"],r["slope"],r["slope_ci95"])


if __name__=="__main__":
    main()
