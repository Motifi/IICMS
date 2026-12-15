"""Offline batched labelling for a fast, amortized coordination policy.

The teacher has the same arrived observation as the CPU controller. Candidate
rates are computed by its learned response, never by simulating the test scene.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from scripts.peer_control import digest, write, sources
from scripts.wcl_data import CONTEXT, PLAN, RADIO_FILES
from scripts.wcl_fit import read, read_bank
from scripts.wcl_value import State, Utility, _JT, _LENGTH, _SERVE, _PROTECT


class Batch:
    """B is a batch of states, C alternative joint actions per state."""
    def __init__(self, state, device):
        self.device = device
        tensor = lambda a: torch.as_tensor(a,device=device)
        self.s = {k:tensor(x)[:,None] for k,x in vars(state).items()}
        self.B = len(state.g)
        self.idx = self.s['order']
        self.mapping = torch.nn.functional.one_hot(self.idx[:,0].flatten(1),30).float()
        self.jt,self.length = tensor(_JT), tensor(_LENGTH)
        self.serve,self.protect = tensor(_SERVE),tensor(_PROTECT)
        self.b = torch.arange(self.B,device=device)
        self.u = torch.arange(30,device=device)

    def scatter(self,x):
        return x.flatten(2) @ self.mapping

    def take(self,x):
        index = self.idx.flatten(2).expand(-1,x.shape[1],-1)
        return x.gather(2,index).view(self.B,x.shape[1],30,5)

    def features(self,a):
        s = self.s
        k = a.shape[1]
        active, protect = self.serve[a],self.protect[a]
        length = self.length[a]
        joint = self.jt[a]
        g,q = s['top'],s['q']
        mass = (g*active).sum(3)
        branch = active * ((g*q) / (mass+.4*s['d'])[...,None].clamp_min(1e-12))**1.5
        power = branch / self.take(self.scatter(branch)).clamp_min(1e-12)
        streams = self.scatter(active)
        count = self.take(streams)
        nprotect = self.take(self.scatter(protect))
        jt_ap = self.take(self.scatter(power*joint[...,None]))
        edges = torch.where(joint[...,None], active*(length[...,None]-1),
                            protect+active*protect.sum(3,keepdim=True))
        capacity = (s['cap']-1.5872*self.scatter(edges)).clamp_min(0.) / streams.clamp_min(1.)
        headroom = self.take(capacity)
        bottleneck = torch.where(active>0,headroom,100.).amin(3)
        busy = (streams > 0).float()
        used = self.take(busy)
        residual_power = (used-power).clamp_min(0.)
        nulling = (active+protect*(2./nprotect.clamp_min(1.)).clamp_max(1.)).clamp_max(1.)
        effective = nulling * residual_power + (1.-nulling)*torch.minimum(residual_power,jt_ap)
        leak = g*(residual_power-s['loss']*effective)
        external = (s['outside']*busy[:,:,None]).sum(3)
        dense = g.new_zeros((self.B,k,30,30)).scatter_(3,self.idx.expand(-1,k,-1,-1),power)
        other = dense.roll(10,2)+dense.roll(-10,2)
        aligned = (s['g']*s['quality']*other).sum(3)
        coherent = (4.*g*q*power).sqrt().sum(3).square()
        residual = ((1.-q)*g*power).sum(3)
        interference = 1.+external+leak.sum(3)+3.*aligned
        signal = coherent+residual
        rate = 12.858*torch.log2(1.+signal/(1.9952623*interference))
        capped = torch.minimum(bottleneck.clamp_max(80.),rate)
        switched = (active-s['previous']).abs().sum(3)
        log = torch.log1p
        fields = [
            s['v'][...,None]/30.,(s['elapsed'][...,None]>0).float(),s['rate']/80.,
            joint,length/5.,a==8,(active*(count>4)).sum(3),log(mass),log(coherent),log(residual),
            log(interference),log(signal/interference),log(aligned),log(external),log(s['d']),
            log(leak.sum(3)),rate/80.,capped/80.,bottleneck/80.,switched,
            (s['prev'].sum(3)-s['previous'].sum(3)).clamp_min(0.),(power*q).sum(3),
            (active*s['top_delay']).sum(3)/10.,(active*jt_ap).sum(3),
            (protect*(1.-jt_ap)*used).sum(3),(g*power/(s['d'][...,None]+1.)).sum(3)]
        local = [
            log(g),log(g/g[...,:1].clamp_min(1e-12)),q,s['pilot'],active,protect,power,
            (power*q*g/(s['d'][...,None]+1.)).clamp_max(5.),count/4.,nprotect/2.,jt_ap,
            log(leak),used,headroom/80.,s['requested']/4.,s['top_cap']/100.,s['top_delay']/10.,
            s['previous'],self.take(s['streams'])/4.,self.take(s['price_mass'])/4.]
        global_x = torch.stack(torch.broadcast_tensors(*fields),-1)
        local_x = torch.stack(torch.broadcast_tensors(*local),-1)
        return torch.cat([global_x,local_x.flatten(3)],-1)

    def changes(self,a,model,options):
        n = len(options)
        users = self.u.repeat_interleave(n)
        trial = a[:,None,:].expand(-1,30*n+1,-1).clone()
        trial[:,torch.arange(len(users),device=self.device),users] = options.repeat(30)
        scores = model(self.features(trial)).sum(-1)
        return (scores[:,:-1]-scores[:,-1:]).view(self.B,30,n)

    def label(self, model, options, rounds):
        choices = torch.as_tensor(options,device=self.device)
        # Idle-site initialization never reads the actual served-user count.
        a = torch.where(self.s['requested'][:,0,:,1] == 0,0,4)
        for _ in range(rounds):
            scores = self.changes(a,model,choices)
            gain,best = scores.max(2)
            pick = torch.where(gain>1e-3,choices[best],a)
            rank = (-gain).argsort(stable=True).argsort()
            candidates = torch.where(rank[:,None,:]<self.u[None,:,None]+1,pick[:,None],a[:,None])
            candidates = torch.cat([a[:,None],candidates],1)
            total = model(self.features(candidates)).sum(-1)
            a = candidates[self.b,total.argmax(1)]
        return a, self.changes(a,model,choices)


class Frozen:
    def __init__(self,utility,device):
        x = lambda a: torch.as_tensor(a,device=device)
        self.mean,self.std = x(utility.mean),x(utility.std)
        self.weights = [(x(w),x(b)) for w,b in utility.layers]

    def __call__(self,h):
        h = ((h-self.mean)/self.std).clamp(-6.,6.)
        for w,b in self.weights[:-1]:
            h = torch.nn.functional.silu(h@w+b)
        w,b = self.weights[-1]
        return 96.*torch.sigmoid((h@w+b)[...,0])


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = lambda: sources(PLAN,*RADIO_FILES,Path(__file__),*(ROOT/f'scripts/wcl_{x}.py' for x in ('value','data','fit')))
    src = files()
    arr,split,cfg = read_bank(a.bank,a.train,a.check)
    opts = a.choices
    if (len(set(opts)) != len(opts) or not {0,4} <= set(opts) <= set(range(9))
            or a.rounds < 1 or a.batch < 1):
        raise ValueError('Invalid teacher search')
    info = read(a.fit/'config.json')
    if (info['bank'] != digest(a.bank/'completed.json') or info['train'] != cfg['layouts'][:a.train]
            or info['diagnostic'] != cfg['layouts'][a.train:]):
        raise ValueError('Teacher uses different layouts or data split')
    manifest = read(a.fit/'completed.json')
    for k,v in manifest['hashes'].items():
        if digest(a.fit/k) != v:
            raise ValueError('Changed fit')
    a.root.mkdir(parents=True,exist_ok=False)
    write(a.root/'source_sha256.json',src)
    write(a.root/'config.json',dict(protocol='wcl-search-labels-v2',fit=digest(a.fit/'completed.json'),
          bank=info['bank'], train_pairs=split, options=opts, rounds=a.rounds, seeds=a.seeds,
          batch=a.batch,device=a.device,numpy=np.__version__,torch=str(torch.__version__)))
    length = len(arr['action'])
    taps = cfg['radio']['taps']
    for seed in a.seeds:
        started = time.perf_counter()
        sha = read(a.fit/str(seed)/'completed.json')['sha256']
        net = Utility(a.fit/str(seed)/'final.npz',sha)
        model = Frozen(net,a.device)
        targets,changes = [],[]
        for off in range(0,length,a.batch):
            idx = slice(off,off+a.batch)
            state = State({k:arr[k][idx] for k in CONTEXT},taps)
            batch = Batch(state,a.device)
            if not off:
                act = arr['action'][idx].astype(np.int64)
                out = batch.features(torch.tensor(act,device=a.device)[:,None])
                np.testing.assert_allclose(out.cpu().numpy()[:,0],state.features(act),atol=3e-5,rtol=2e-5)
                np.testing.assert_allclose(model(out).cpu().numpy()[:,0],net(state,act),atol=.001,rtol=1e-5)
            action,delta = batch.label(model,opts,a.rounds)
            targets.append(action.cpu().numpy().astype(np.int8))
            changes.append(delta.cpu().numpy())
            if not off % (32*a.batch):
                write(a.root/'progress.json',dict(seed=seed,steps=off,total=length,seconds=time.perf_counter()-started))
        targets,changes = np.concatenate(targets),np.concatenate(changes)
        if not np.isfinite(changes).all() or not np.isin(targets,opts).all():
            raise ValueError('Invalid label data')
        np.savez_compressed(a.root/f'{seed}.npz',action=targets,changes=changes)
        print(seed,'seconds',time.perf_counter()-started,'targets',np.bincount(targets.ravel(),minlength=9),
              'residual',changes.max(-1).mean(),flush=True)
    if src != files():
        raise ValueError('Teacher source drift')
    write(a.root/'completed.json',dict(hashes={x:digest(a.root/x) for x in
         ['config.json','source_sha256.json',*[f'{s}.npz' for s in a.seeds]]}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank','fit','root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[827,137,431])
    parser.add_argument('--choices',type=int,nargs='+',default=[0,1,4,5,7,8])
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--train',type=int,default=1024)
    parser.add_argument('--check',type=int,default=128)
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--device',default='cuda')
    main(parser.parse_args())
