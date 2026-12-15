"""Train feed-forward graph and parameter-matched dense policies on the same search."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.nn.functional import silu

from scripts.peer_control import digest, sources, write
from scripts.wcl_data import CONTEXT, PLAN, RADIO_FILES
from scripts.wcl_fit import read, read_bank
from scripts.wcl_student import inputs, Student
from scripts.wcl_value import State


class Policy(nn.Module):
    def __init__(self,kind,classes):
        super().__init__()
        if kind not in ('graph','dense'):
            raise ValueError('Unknown policy')
        self.kind = kind
        self.layers = nn.ModuleDict()
        sizes = dict(head0=(112,64),head1=(64,classes))
        if kind == 'graph':
            sizes.update(node0=(126,64),node1=(64,32),send0=(57,32),send1=(32,16),
                         back0=(52,32),back1=(32,16))
        else:
            sizes.update(node0=(126,96),node1=(96,64),head0=(64,64))
        for k,v in sizes.items():
            self.layers[k] = nn.Linear(*v)

    def forward(self,z,idx):
        layers = self.layers
        def hidden(x,k):
            return silu(layers[k](x))
        h = hidden(hidden(z,'node0'),'node1')
        if self.kind == 'graph':
            b = len(z)
            local = z[:,:,26:].reshape(b,30,5,20)
            end = h[:,:,None,:].expand(-1,-1,5,-1)
            rank = torch.eye(5,device=z.device).expand(b,30,-1,-1)
            source = torch.cat([end,local,rank],3)
            edge = hidden(hidden(source,'send0'),'send1')
            # Dense incidence products avoid CUDA scatter-add order dependence.
            incidence = (idx.reshape(b,150,1) == torch.arange(30,device=z.device)).float()
            total = incidence.transpose(1,2) @ edge.reshape(b,150,-1)
            other = (incidence @ total).view_as(edge) - edge
            rec = hidden(hidden(torch.cat([edge,other,local],3),'back0'),'back1')
            h = torch.cat([h,rec.flatten(2)],2)
        return layers['head1'](hidden(h,'head0'))


def distill(a,root,seed,kind,x,idx,split,mean,std,opts,taps):
    start = time.monotonic()
    target = root/str(seed)
    target.mkdir()
    with np.load(a.labels/f'{seed}.npz',allow_pickle=False) as z:
        hard = z['action'][...,None] == np.asarray(opts)
        delta = torch.as_tensor(z['changes'],device=a.device)
    if (hard.shape != (*x.shape[:2],len(opts)) or not (hard.sum(-1)==1).all() or
            delta.shape != hard.shape or not torch.isfinite(delta).all()):
        raise ValueError('Bad search targets')
    hard = torch.as_tensor(hard,device=a.device).float()
    soft = torch.softmax(delta/a.temperature,dim=-1)
    weights = .5+.5*torch.sqrt((delta.amax(2)-delta.amin(2)).clamp(0.,36.)/6.)
    target_probs = weights[...,None]*((1.-a.soft)*hard+a.soft*soft)
    torch.manual_seed(seed)
    net = Policy(kind,len(opts)).to(a.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.0001)
    records = []
    for i in range(a.epochs):
        net.train()
        for at in torch.randperm(split,device=a.device).split(a.batch):
            logits = net(x[at],idx[at])
            loss = -(target_probs[at]*torch.log_softmax(logits,-1)).sum(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        schedule.step()
        if i == 0 or (i+1)%5 == 0 or i==a.epochs-1:
            net.eval()
            with torch.inference_mode():
                y = torch.cat([net(a,b) for a,b in zip(x[split:].split(512),idx[split:].split(512))])
                chosen = y.argmax(-1)
                acc = (chosen==hard[split:].argmax(-1)).float().mean()
                regret = delta[split:].amax(-1)-delta[split:].gather(-1,chosen[...,None])[...,0]
                records.append(dict(epoch=i+1,match=acc.item(),mean_local_regret=regret.mean().item(),
                                    loss=loss.item()))
                print(seed,kind,records[-1],flush=True)
                write(target/'history.json',records)
    params = dict(mean=mean.cpu().numpy(),std=std.cpu().numpy(),choices=np.array(opts),taps=taps)
    for k,layer in net.layers.items():
        params[k+'_w'] = layer.weight.detach().cpu().numpy().T.copy()
        params[k+'_b'] = layer.bias.detach().cpu().numpy()
    path = target/'final.npz'
    np.savez_compressed(path,**params)
    student = Student(path,digest(path))
    n = min(20,len(y))
    raw = (x[split:split+n]*std+mean).cpu().numpy()
    decoded = np.stack([student.logits(z,j) for z,j in zip(raw,idx[split:split+n].cpu().numpy())])
    original = y[:n].cpu().numpy()
    np.testing.assert_allclose(decoded,original,rtol=1e-4,atol=2e-4)
    write(target/'completed.json',dict(seed=seed,kind=kind,selection='fixed final',sha256=digest(path),
          parameters=sum(p.numel() for p in net.parameters()),metrics=records[-1],
          cpu_max_abs=float(np.max(np.abs(decoded-original))),seconds=time.monotonic()-start))


def train(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.epochs<1 or not 0 <= a.soft <= 1 or a.temperature<=0:
        raise ValueError('Invalid training options')
    files = lambda: sources(PLAN,*RADIO_FILES,Path(__file__),
          *(ROOT/f'scripts/wcl_{x}.py' for x in ('data','value','fit','teacher','student')))
    src = files()
    meta = read(a.labels/'completed.json')
    for k,v in meta['hashes'].items():
        if digest(a.labels/k)!=v:
            raise ValueError('Label hash mismatch')
    arr,split,cfg = read_bank(a.bank,a.train,a.check)
    labels = read(a.labels/'config.json')
    if (labels['bank']!=digest(a.bank/'completed.json') or split!=labels['train_pairs']
            or not set(a.seeds)<=set(labels['seeds'])):
        raise ValueError('Mismatch with label generator')
    taps = cfg['radio']['taps']
    parts = []
    for i in range(0,len(arr['action']),256):
        s = State({k:arr[k][i:i+256] for k in CONTEXT},taps)
        parts.append(inputs(s))
    x,idx = [torch.as_tensor(np.concatenate(z),device=a.device) for z in zip(*parts)]
    std,mean = torch.std_mean(x[:split],dim=(0,1),unbiased=False)
    std = std.clamp_min(.03)
    x = ((x-mean)/std).clamp(-6.,6.)
    for kind in a.kinds:
        root = a.root/kind
        root.mkdir(parents=True,exist_ok=False)
        write(root/'source_sha256.json',src)
        write(root/'config.json',dict(protocol='wcl-student-v2',kind=kind,bank=labels['bank'],
              labels=digest(a.labels/'completed.json'),train_pairs=split,epochs=a.epochs,batch=a.batch,
              soft=a.soft,temperature=a.temperature,seeds=a.seeds,device=a.device,
              numpy=np.__version__,torch=str(torch.__version__)))
        for seed in a.seeds:
            distill(a,root,seed,kind,x,idx,split,mean,std,labels['options'],taps)
        if src!=files() or meta!=read(a.labels/'completed.json'):
            raise ValueError('Inputs changed')
        write(root/'completed.json',dict(hashes={k:digest(root/k) for k in
             ['config.json','source_sha256.json',*[f'{s}/completed.json' for s in a.seeds]]}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank','labels','root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--train',type=int,default=1024)
    parser.add_argument('--check',type=int,default=128)
    parser.add_argument('--seeds',type=int,nargs='+',default=[827,137,431])
    parser.add_argument('--kinds',choices=['graph','dense'],nargs='+',default=['graph','dense'])
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--batch',type=int,default=256)
    parser.add_argument('--temperature',type=float,default=1.)
    parser.add_argument('--soft',type=float,default=.5)
    parser.add_argument('--device',default='cuda')
    train(parser.parse_args())
