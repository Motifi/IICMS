"""Two-column mechanism figure for the historical spatial actor, not the new model."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_control import write, digest


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def make(study, root):
    grid = study/'probe-grid-final/means.csv'
    effects = study/'probe-audit/unilateral.csv'
    rows = read(grid)
    values = {(int(r['geometry']), int(r['doppler']), r['policy']):float(r['mbps']) for r in rows}
    focal = {(int(r['speed']),r['target']):[float(r[k]) for k in ('mean','lo','hi')]
             for r in read(effects) if r['policy']=='attention-827' and r['ms']=='100'
             and r['contrast']=='jt2-nc'}
    root.mkdir(exist_ok=False, parents=True)
    write(root/'config.json',dict(protocol='peer-motion-mechanism-figure-v1',
        sources={str(k):digest(k) for k in (grid,effects)}, actor='attention-827', seconds=5,
        execution='deterministic', ci='paired layout percentile, four development layouts'))
    write(root/'source_sha256.json',{'scripts/motion_mechanism.py':digest(Path(__file__))})
    with plt.rc_context({'font.size':8,'pdf.fonttype':42,'font.family':'DejaVu Sans',
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#708392',
                         'text.color':'#1c3045','axes.labelcolor':'#1c3045',
                         'xtick.color':'#1c3045','ytick.color':'#1c3045'}):
        fig, (ax,bx) = plt.subplots(1,2,figsize=(7.1,2.94))
        fig.subplots_adjust(left=.09,right=.988,bottom=.31,top=.76,wspace=.40)
        fig.text(.015,.934,'Why does the spatial policy lose its lead?',weight='bold',size=9)
        fig.text(.986,.934,'Development, 5 s  |  deterministic  |  seed 827',ha='right',size=7.5)
        for a in (ax,bx):
            a.grid(axis='y',color='#d8e2e9',lw=.5)
            a.set_axisbelow(True)
            a.tick_params(length=0)
            a.axhline(0,color='#536875',lw=.8)
        ax.set_title('(a) Spatial TF minus greedy',loc='left',size=8,weight='bold',pad=6)
        ax.set_ylabel('Sum-rate gain (Mbps)')
        ax.set_xticks([0,1],['3','30'])
        ax.set_xlabel('RWP speed (m/s)')
        for j,d in enumerate([3,30]):
            vals = [values[g,d,'attention-827']-values[g,d,'greedy'] for g in (3,30)]
            bars = ax.bar(np.arange(2)+(j-.5)*.36,vals,width=.32,color=['#006196','#c35424'][j],
                          label=f'Doppler at {d} m/s')
            ax.bar_label(bars,fmt='%+.1f',padding=2,fontsize=7)
        ax.set_ylim(-27,55)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.33),ncol=2,frameon=False,
                  fontsize=7.1,columnspacing=1.0,handlelength=1.3)
        bx.set_title('(b) One UE switches from NC to JT-L2',loc='left',size=8,weight='bold',pad=6)
        bx.set_ylabel('100 ms rate change (Mbps)')
        bx.set_xlabel('UE speed (m/s)')
        bx.set_xticks([0,1,2],['3','15','30'])
        for j,(k,name) in enumerate([('own','Focal UE'),('others','Other UEs'),('system','System')]):
            mean, low, high = np.array([focal[v,k] for v in (3,15,30)]).T
            bx.errorbar(np.arange(3)+(j-1)*.13, mean, [mean-low,high-mean], marker='osD'[j],
                        markersize=4,color=['#006196','#c35424','#007663'][j],
                        label=name,ls='none',capsize=2,elinewidth=1.)
        bx.set_xlim(-.43,2.43)
        bx.set_ylim(-11.5,8)
        bx.legend(loc='upper center',bbox_to_anchor=(.5,-.33),ncol=3,frameon=False,
                  fontsize=7.2,columnspacing=1.2,handlelength=.8)
        fig.savefig(root/'mechanism.pdf')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    make(args.study, args.root)
