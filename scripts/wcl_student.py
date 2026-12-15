"""Fast shared policies trained on the offline coordination search.

The graph version sums messages from users listing the same candidate AP.
The dense control sees exactly the same per-user summaries before this
exchange. Both export a NumPy-only, deterministic decision rule.
"""
from pathlib import Path
import numpy as np

from scripts.peer_control import digest
from scripts.wcl_data import context
from scripts.wcl_predict import ReportSpeed
from scripts.wcl_value import State


def inputs(state):
    """All features use a notional, known joint initialization."""
    initial = np.where(state.requested[:,:,1]==0,0,4)
    return state.features(initial), state.order


class Student:
    def __init__(self,path,sha):
        if digest(Path(path)) != sha:
            raise ValueError('Student hash mismatch')
        with np.load(path,allow_pickle=False) as f:
            self.params = dict(f)
        self.estimator = ReportSpeed()

    def logits(self,x,idx):
        params = self.params
        def linear(z,k):
            return z @ params[k+'_w']+params[k+'_b']
        def hidden(z,k):
            y = linear(z,k)
            return y / (1.+np.exp(np.clip(-y,-40.,40.)))
        z = ((x-params['mean'])/params['std']).clip(-6.,6.)
        h = hidden(hidden(z,'node0'),'node1')
        if 'send0_w' in params:
            local = z[:,26:].reshape(30,5,20)
            end = np.broadcast_to(h[:,None,:],(30,5,h.shape[-1]))
            rank = np.broadcast_to(np.eye(5,dtype='f'),(30,5,5))
            source = np.concatenate([end,local,rank],2)
            edge = hidden(hidden(source,'send0'),'send1')
            totals = np.zeros((30,edge.shape[-1]),dtype='f')
            np.add.at(totals,idx,edge)
            other = totals[idx]-edge
            rec = hidden(hidden(np.concatenate([edge,other,local],2),'back0'),'back1')
            h = np.concatenate([h,rec.reshape(30,-1)],1)
        return linear(hidden(h,'head0'),'head1')

    def __call__(self,c):
        obs = context(c,self.estimator)
        x,idx = inputs(State(obs,int(self.params['taps'])))
        return self.params['choices'][self.logits(x[0],idx[0]).argmax(1)]
