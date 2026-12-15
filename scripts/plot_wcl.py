"""Deterministic delivery, sensitivity and tail figures from verified study records."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from scripts.peer_control import digest,write
from scripts.wcl_policy import read
from scripts.wcl_stats import csv_table


NAMES = {'graph':'Graph policy','dense':'Dense student','st-adapt':'Adapted ST',
         'mlp-adapt':'Adapted MLP','st-v1':'Previous ST','greedy':'Original greedy',
         'predict-192':'Paired ST + 192 taps','matched-greedy':'Matched greedy','mmse-192':'Local MMSE, 192 taps',
         'full-192':'All-user, 192 taps','analytic':'Analytic search','mmse-frac':'Local MMSE, fractional',
         'greedy-predict':'Greedy + prediction','greedy-equal':'Greedy + equal power',
         'greedy-single':'Greedy + one pilot','greedy-power':'Greedy + projected power',
         'fixed-NC':'Fixed NC','fixed-JT2':'Fixed JT-L2','selective-CB2':'Fixed CB-L2, selective',
         'dynamic-rssi':'Dynamic RSSI','ordinary':'Ordinary regression',
         'graph-single':'One pilot','graph-common':'Common spectrum','graph-unchecked':'Unchecked speed',
         'graph-margin':'Fixed +1 m/s','graph-individual':'UE-only spectrum',
         'graph-equal':'Graph + equal power','selective':'Selective protection',
         'graph-raw':'No switch penalty','graph-cb':'CB enabled, no penalty',
         'st-long':'Adapted ST, 192 taps','st-predict':'Previous ST + 192 taps',
         'graph-long':'Graph, 192 taps'}
INK = '#182f46'
TEAL = '#007a72'
COLORS = [TEAL,'#b7521a','#3758a5','#713c89','#586777','#924962']
MARKERS = ['o','s','^','D','v','P']
DASHES = ['-','--','-.',':','--','-.']


def label(key):
    return NAMES.get(key,key)


def settings():
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':8.4,'text.color':INK,'axes.labelcolor':INK,
        'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#596875',
        'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,
        'xtick.major.size':3,'ytick.major.size':3,'axes.titleweight':'bold',
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.8,'legend.frameon':False,
        'axes.labelsize':8.5,'axes.titlesize':9,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.unicode_minus':True,'savefig.facecolor':'white',
    })


def table(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def verified(folder,record):
    for f,h in record['hashes'].items():
        if digest(folder/f)!=h:
            raise ValueError(f'Changed input {folder/f}')


def panel(folder):
    info = read(folder/'analysis.json')
    verified(folder,info)
    series = {}
    for row in table(folder/'speeds.csv'):
        k,v = row['name'],int(row['speed'])
        if v in series.setdefault(k,{}):
            raise ValueError('Repeated speed')
        series[k][v] = {field:float(x) for field,x in row.items() if field not in ('name','speed')}
    speeds = sorted(series[info['selected']])
    if any(sorted(x)!=speeds for x in series.values()):
        raise ValueError('Unaligned speeds')
    contrast = table(folder/'contrasts.csv')
    return dict(info=info,series=series,speeds=speeds,contrast=contrast)


def frame(ax,title,xlabel,ylabel,*,speeds=None):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dbe3e7',linewidth=.6)
    ax.set_title(title,loc='left',pad=7)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    if speeds is not None:
        ax.set_xticks(speeds)
    ax.margins(x=.075,y=.09)


def style(j):
    return dict(color=COLORS[j],ls=DASHES[j],marker=MARKERS[j],lw=1.8 if j==0 else 1.35,
                ms=4.8 if j==0 else 4.2,mfc='white',mew=1.25)


def save(fig,out,stem):
    for ext in ('eps','pdf','png','svg'):
        fig.savefig(out/f'{stem}.{ext}',dpi=320)
    plt.close(fig)


def note(fig,text):
    fig.text(.5,.023,text,ha='center',va='bottom',fontsize=7.1,color='#4a5c6a')


def sweep(p,out):
    names = [p['info']['selected'],*p['info']['primary']]
    fig,axes = plt.subplots(1,2,figsize=(7.16,3.18))
    fig.subplots_adjust(left=.098,right=.978,bottom=.245,top=.76,wspace=.34)
    speeds = p['speeds']
    for idx,(ax,field,title,unit) in enumerate(zip(axes,['mbps','retention_pct'],
            ['(a) Unique downlink delivery','(b) Retention from the first speed'],
            ['Delivered sum rate (Mbps)','Ratio of mean rates (%)'])):
        frame(ax,title,'Speed (m/s)',unit,speeds=speeds)
        for j,name in enumerate(names):
            rows = [p['series'][name][v] for v in speeds]
            y,lo,hi = [np.array([r[field+suffix] for r in rows]) for suffix in ('','_lo','_hi')]
            ax.plot(speeds,y,zorder=8-j,**style(j))
            ax.vlines(np.array(speeds)+.17*(j-1.5),lo,hi,color=COLORS[j],lw=.8)
        ax.yaxis.set_major_locator(MaxNLocator(6))
    fig.legend(handles=[Line2D([],[],label=label(n),**style(i)) for i,n in enumerate(names)],
               ncol=len(names),loc='upper center',bbox_to_anchor=(.5,.998),columnspacing=1.5)
    note(fig,'Deterministic execution   /   '+p['info']['stage'].capitalize()+
         '   /   Bars show marginal 95% crossed bootstrap intervals')
    save(fig,out,'delivery-speed')


def margins(p,out):
    rows = [x for x in p['contrast'] if x['speed']=='mean']
    rows.sort(key=lambda x:float(x['delta_mbps']),reverse=True)
    fig,ax = plt.subplots(figsize=(7.16,1.06+.225*len(rows)))
    fig.subplots_adjust(left=.295,right=.73,bottom=.17,top=.89)
    ax.axvline(0.,color='#83919c',ls='--',lw=.9)
    for i,row in enumerate(rows):
        color = TEAL if row['primary_lcb'] else '#385981'
        y = len(rows)-1-i
        x,lo,hi = [float(row['delta_mbps'+s]) for s in ('','_lo','_hi')]
        ax.hlines(y,lo,hi,lw=1.4,color=color)
        ax.plot(x,y,marker='D' if row['primary_lcb'] else 'o',ms=4.1,color=color)
        ax.text(1.045,y,f'{x:+.1f}',ha='left',va='center',transform=ax.get_yaxis_transform(),fontsize=7.8)
        ax.text(1.395,y,f"{row['wins']}/{row['layouts']}",ha='right',va='center',
                transform=ax.get_yaxis_transform(),fontsize=7.8)
    for x,t,align in [(1.045,'Mbps','left'),(1.395,'Wins','right')]:
        ax.text(x,1.035,t,ha=align,va='bottom',transform=ax.transAxes,weight='bold',fontsize=8)
    ax.set_yticks(np.arange(len(rows))[::-1],[label(r['control']) for r in rows])
    ax.set_ylim(-.65,len(rows)-.35)
    ax.tick_params(axis='y',length=0,pad=6)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x',color='#dee5e9',linewidth=.55)
    ax.set_axisbelow(True)
    ax.set_title('Equal-speed mean difference',loc='left',pad=8)
    ax.set_xlabel(label(p['info']['selected'])+' minus control (Mbps)')
    note(fig,'Deterministic delivery   /   '+p['info']['stage'].capitalize()+
         '   /   Marginal 95% intervals   /   Diamonds mark primary controls')
    save(fig,out,'control-margins')


def stress(stress_data,offset_data,out):
    fig,axes = plt.subplots(1,2,figsize=(7.16,3.55))
    fig.subplots_adjust(left=.098,right=.98,bottom=.355,top=.855,wspace=.27)
    for j,(ax,p,title) in enumerate(zip(axes,[stress_data,offset_data],
                    ['(a) Mixed speeds, 45–95 Mbps links','(b) Doppler offset of +1 m/s'])):
        frame(ax,title,'Nominal speed (m/s)','Delivered sum rate (Mbps)' if not j else '')
        names = [p['info']['selected'],*p['info']['primary']]
        speeds = p['speeds']
        if len(names)!=4 or len(speeds)!=2:
            raise ValueError('Expected four methods and two speeds')
        upper = 0.
        for k,name in enumerate(names):
            group = [p['series'][name][v] for v in speeds]
            y,lo,hi = [np.array([z['mbps'+s] for z in group]) for s in ('','_lo','_hi')]
            upper = max(upper,float(hi.max()))
            x = np.arange(2)+.19*(k-1.5)
            ax.bar(x,y,.166,color=COLORS[k],label=label(name),
                   edgecolor='white',lw=.45,hatch=['','//','...','xx'][k])
            ax.vlines(x,lo,hi,color=INK,lw=1.)
            ax.hlines(hi,x-.023,x+.023,color=INK,lw=.9)
            ax.hlines(lo,x-.023,x+.023,color=INK,lw=.9)
        ax.set_xticks(np.arange(2),speeds)
        ax.set_ylim(0,1.06*upper)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.275),ncol=2,columnspacing=.8,
                  handlelength=1.35,handletextpad=.45,borderaxespad=0.,fontsize=7.3)
    note(fig,'Deterministic execution   /   Independent sensitivity panels   /   Marginal 95% intervals')
    save(fig,out,'sensitivity')


def mechanisms(folder,out):
    verified(folder,read(folder/'completed.json'))
    pilot = [r for r in table(folder/'pilot.csv') if r['profile']=='base']
    pairs = table(folder/'twins.csv')
    fig,axes = plt.subplots(1,2,figsize=(7.16,3.18))
    fig.subplots_adjust(left=.105,right=.978,bottom=.25,top=.845,wspace=.39)
    a,b = axes
    speeds = sorted(set(int(r['speed']) for r in pilot))
    frame(a,'(a) Strongest pilot-time link','Speed (m/s)','Normalized MSE',speeds=speeds)
    for i,method,name in [(1,'single','Single pilot'),(0,'common','64-tap predictor')]:
        m = [np.mean([float(r['top1']) for r in pilot
                      if int(r['speed'])==v and r['method']==method]) for v in speeds]
        a.plot(speeds,m,label=name,**style(i))
    a.set_ylim(bottom=0)
    a.legend(loc='upper left')
    frame(b,'(b) Conditional change variance','Independent noise (Mbps²)','Matched noise (Mbps²)')
    values = np.array([[float(r[k]) for k in ('independent_var','paired_var')] for r in pairs])
    if not len(values) or not np.isfinite(values).all() or values.min()<0:
        raise ValueError('Invalid conditional variance')
    xmax,ymax = np.maximum(values.max(0)*1.12,.05)
    b.set(xlim=(0,xmax),ylim=(-.045*ymax,ymax))
    b.plot([0,xmax],[0,.1*xmax],'--',lw=.9,color='#778492')
    for i,v in enumerate(sorted({int(r['speed']) for r in pairs})):
        x = [r for r in pairs if int(r['speed'])==v]
        b.plot([float(r['independent_var']) for r in x],[float(r['paired_var']) for r in x],
               ls='none',marker=MARKERS[i],mfc='white',mew=1.,ms=4.2,color=COLORS[i],label=f'{v} m/s')
    b.legend(loc='upper left',fontsize=7,handlelength=1.1)
    note(fig,'Development diagnostics   /   Fixed histories   /   Dashed line marks 10% of the independent-noise variance')
    save(fig,out,'mechanisms')


def user_cdf(root,p,out):
    rows = table(root/'results.csv')
    names = [p['info']['selected'],*p['info']['primary']]
    speeds = [p['speeds'][0],p['speeds'][-1]]
    fig,axes = plt.subplots(1,2,figsize=(7.16,3.1))
    fig.subplots_adjust(left=.095,right=.975,bottom=.25,top=.76,wspace=.23)
    points = []
    for i,(ax,speed) in enumerate(zip(axes,speeds)):
        frame(ax,f"({'ab'[i]}) {speed} m/s",'UE time-average delivery (Mbps)',
              'Empirical CDF' if i==0 else '')
        for j,name in enumerate(names):
            values = []
            for r in rows:
                if r['name']!=name or int(r['speed'])!=speed:
                    continue
                path = root/'traces'/name/r['seed']/f"{r['layout']}-{speed}.npz"
                if digest(path)!=r['sha256']:
                    raise ValueError('Wrong CDF trajectory')
                with np.load(path,allow_pickle=False) as f:
                    values.extend(f['window_ue_mbps'].mean(0))
            x = np.sort(values)
            y = np.arange(1,len(x)+1)/len(x)
            ax.step(np.r_[0.,x],np.r_[0.,y],where='post',color=COLORS[j],ls=DASHES[j],lw=1.4)
            points.extend(dict(speed=speed,name=name,mbps=r,cdf=m) for r,m in zip(x,y))
        ax.set(xlim=(0,81),ylim=(0,1.02))
    fig.legend(handles=[Line2D([],[],label=label(n),c=COLORS[i],ls=DASHES[i],lw=1.5)
                        for i,n in enumerate(names)],
               ncol=4,loc='upper center',bbox_to_anchor=(.5,.998),columnspacing=1.5)
    note(fig,'Deterministic execution   /   '+p['info']['stage'].capitalize()+
         '   /   Pooled UE rates, descriptive only')
    csv_table(out/'pooled-ue-cdf.csv',points)
    save(fig,out,'user-delivery-cdf')


def run(root,out):
    completed = read(root/'completed.json')
    if digest(root/'lock.json')!=completed['signature']:
        raise ValueError('Wrong study registration')
    source = {}
    panels = {}
    for key in ('confirmation','stress','offset'):
        result = root/key
        summary = root/(key+'-analysis')
        if (digest(result/'completed.json')!=completed['hashes'][key] or
                digest(summary/'analysis.json')!=completed['analysis'][key]):
            raise ValueError('Changed panel or analysis')
        verified(result,read(result/'completed.json'))
        doc = panel(summary)
        if (doc['info']['stage']!=key or doc['info']['study']!=completed['hashes'][key]
                or read(result/'config.json')['execution']!='deterministic'):
            raise ValueError('Mismatched execution protocol')
        panels[key] = doc
        source[key] = completed['analysis'][key]
    out.mkdir(exist_ok=False,parents=True)
    settings()
    main = panels['confirmation']
    sweep(main,out)
    margins(main,out)
    stress(panels['stress'],panels['offset'],out)
    user_cdf(root/'confirmation',main,out)
    if (root.parent/'mechanisms'/'completed.json').is_file():
        mechanisms(root.parent/'mechanisms',out)
        source['mechanisms'] = digest(root.parent/'mechanisms'/'completed.json')
    write(out/'figures.json',dict(source=digest(Path(__file__)),panels=source,
          registration=completed['signature'],execution='deterministic',
          hashes={p.name:digest(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    options = parser.parse_args()
    run(options.root,options.output)
