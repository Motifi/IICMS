"""Measure how occupancy and primary-AP competition evolve during the registered speed sweep."""
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.train_paper_interference_feedback import configure,SCENES
from evaluate_iicms import initial_state_digest,resolve_fixed_action
from run_mobile_study import read


def main():
    rows=[]
    initial={}
    for v in (0,5,15,30):
        data=read(ROOT/f"analysis_outputs/paper_mobile/fixed_dev_ff8d8a0/v{v}/NC/evaluation.json")
        assert data["evaluation_seeds"]==list(SCENES) and data["evaluation_phase"]=="validation"
        for scene in data["scenarios"]:
            sid=scene["scenario_seed"]
            env,_=configure(data,sid)
            core=env.env
            assert initial_state_digest(env)==scene["initial_state_digest"]
            start=[core.users_xy,core.aps_xy,core.backhaul_caps,core._waypoints,core._radio.codebook]
            if v==0:
                initial[sid]=[x.copy() for x in start]
            else:
                for ref,val in zip(initial[sid],start,strict=True):
                    np.testing.assert_array_equal(ref,val)
            action=resolve_fixed_action(env,"NC")[1]
            encoded=np.eye(9)[np.full(env.num_agent,action)]
            slots=[]
            for _ in range(200):
                radius=np.linalg.norm(core.users_xy/core.map_size-.5,axis=1)
                primary=core._candidate_ap_order()[:,0]
                counts=np.bincount(primary,minlength=core.ap_num)
                _,_,_,infos=env.step(encoded)
                slots.append([radius.mean(),np.count_nonzero(counts),counts[primary].mean(),
                              np.sum(counts*(counts-1)/2),sum(i["inst_rate"] for i in infos)/1e6])
            slots=np.array(slots)
            np.testing.assert_allclose(slots[:,-1].mean(),scene["sum_rate_mbps"],rtol=1e-10)
            for block,values in enumerate(np.array_split(slots,4)):
                rows.append(dict(speed=v,scenario=sid,start_seconds=25*block,
                    **dict(zip(("radius_as_fraction_of_map_width","occupied_primary_aps","users_per_ue_primary",
                                "pairs_sharing_primary","nc_mbps"),values.mean(0)))))
    out=ROOT/"reports/paper-mobile/development/waypoint-geometry.csv"
    with out.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
