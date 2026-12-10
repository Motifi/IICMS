"""Retrospective intervention bandwidth audit restricted to failed development probes."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.collect_qos_candidates import OUT, CONFIG, SPLITS, IICMSMobileDiscreteActionEnv, Schedule, radio_label
import numpy as np

DEST=OUT/'repair_oracle'


def run_scene(sid):
    with np.load(OUT/'dev'/f's{sid}.npz') as source:
        data={k:source[k] for k in ('step','base_fail','single_feasible','single_rates_mbps',
             'single_air_mbps','single_ap_offered_mbps','action_names','ue','obs','req_mbps','cap_mbps')}
    failures=np.flatnonzero(data['base_fail'])
    if not len(failures):
        return []
    env=IICMSMobileDiscreteActionEnv()
    reg=json.loads(CONFIG.read_text())['environment']
    env.configure(Namespace(**(reg|dict(seed=sid,ue_speed=15,num_aps=30))))
    obs=env.reset().reshape(30,4,16)
    core=env.env
    radio=core._radio
    np.testing.assert_array_equal(core._rate_req_mbps,data['req_mbps'])
    np.testing.assert_array_equal(radio.capacity/1e6,data['cap_mbps'])
    names=core.action_names
    assert list(data['action_names'])==names
    anchor=names.index('CB_L5')
    base=np.full(30,anchor)
    onehot=np.eye(9)[base]
    draw=radio.channel_pair
    def capture(*args):
        capture.pair=draw(*args)
        return capture.pair
    radio.channel_pair=capture
    probes={int(data['step'][i]):i for i in failures}
    rows=[]
    for t in range(max(probes)+1):
        if t not in probes:
            obs=env.step_compact(onehot)[0].reshape(30,4,16)
            continue
        i=probes[t]
        np.testing.assert_array_equal(obs,data['obs'][i])
        # Freeze the pre-decision AP ordering and schedules before the baseline step.
        schedules=[]
        for ue in range(30):
            for a in range(9):
                joint=base.copy()
                joint[ue]=a
                mode=[core.joint_actions[k][0] for k in joint]
                schedules.append(Schedule.from_clusters(np.asarray(mode),core._clusters_for_actions(joint),core.ap_num))
        obs=env.step_compact(onehot)[0].reshape(30,4,16)
        pair=capture.pair
        digest=hashlib.sha256(pair[0].tobytes()+pair[1].tobytes()).hexdigest()
        labels=[radio_label(*pair,s,radio) for s in schedules]
        air,rates,offered=[np.stack(z).reshape(30,9,-1) for z in zip(*labels)]
        feasible=(rates>=data['req_mbps']).all(-1)
        air_ok=(air>=data['req_mbps']).all(-1)
        assert not feasible[:,anchor].any()
        focal=int(data['ue'][i])
        np.testing.assert_array_equal(feasible[focal],data['single_feasible'][i])
        errors=[]
        for actual,k in [(air,'single_air_mbps'),(rates,'single_rates_mbps'),(offered,'single_ap_offered_mbps')]:
            np.testing.assert_allclose(actual[focal],data[k][i],atol=1e-9,rtol=1e-12)
            errors.append(np.abs(actual[focal]-data[k][i]).max())
        total=rates.sum(-1)
        successful=np.where(feasible,total,-np.inf)
        u,a=np.unravel_index(successful.argmax(),successful.shape)
        vulnerable=np.flatnonzero(rates[0,anchor]<data['req_mbps'])
        rows.append(dict(scenario=sid,step=t,focal=focal,focal_can_repair=int(feasible[focal].any()),
                         any_ue_can_repair=int(feasible.any()),any_ue_air_possible=int(air_ok.any()),
                         failed_users=' '.join(map(str,vulnerable)),repairing_ues=' '.join(map(str,np.flatnonzero(feasible.any(1)))),
                         repairing_pairs=' '.join(f'{int(x)}:{names[y]}' for x,y in zip(*np.nonzero(feasible))),
                         repairing_failed_ue=int(feasible[vulnerable].any()),successful_substitutions=int(feasible.sum()),
                         best_ue=int(u) if feasible.any() else None,best_action=names[a] if feasible.any() else None,
                         best_feasible_sum_mbps=float(total[u,a]) if feasible.any() else None,
                         max_focal_label_error=float(max(errors)),estimate_actual_sha256=digest))
    env.close()
    return rows


def write_csv(path,rows,columns=None):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns or rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    start,count=SPLITS['dev']
    sids=range(start,start+count)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for group in pool.map(run_scene,sids) for r in group]
    expected = {}
    for sid in sids:
        with np.load(OUT / 'dev' / f's{sid}.npz', allow_pickle=False) as source:
            expected.update({(sid, int(step)): bool(feasible.any())
                             for step, fail, feasible in zip(source['step'], source['base_fail'],
                                                            source['single_feasible']) if fail})
    observed = {(r['scenario'], r['step']): bool(r['focal_can_repair']) for r in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError('Exhaustive replay disagrees with collected failures or focal labels')
    def aggregate(rs):
        any_ue=sum(r['any_ue_can_repair'] for r in rs)
        fixed=sum(r['focal_can_repair'] for r in rs)
        return dict(failures=len(rs),focal_repairable=fixed,any_ue_repairable=any_ue,
                    additional_from_focal_choice=any_ue-fixed,single_ue_insufficient=len(rs)-any_ue,
                    any_ue_air_possible=sum(r['any_ue_air_possible'] for r in rs),
                    failed_ue_itself_can_repair=sum(r['repairing_failed_ue'] for r in rs))
    scenes=[dict(scenario=s,**aggregate([r for r in rows if r['scenario']==s])) for s in sids]
    summary=aggregate(rows)|dict(max_focal_label_error=max((r['max_focal_label_error'] for r in rows),default=None),
                enumerated_ue_actions=len(rows)*270,verified_focal_actions=len(rows)*9)
    DEST.mkdir(exist_ok=True,parents=True)
    fields = ('scenario', 'step', 'focal', 'focal_can_repair', 'any_ue_can_repair', 'any_ue_air_possible',
              'failed_users', 'repairing_ues', 'repairing_pairs', 'repairing_failed_ue',
              'successful_substitutions', 'best_ue', 'best_action', 'best_feasible_sum_mbps',
              'max_focal_label_error', 'estimate_actual_sha256')
    write_csv(DEST/'failed_slots.csv',rows,fields)
    write_csv(DEST/'scenarios.csv',scenes)
    (DEST/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    main()
