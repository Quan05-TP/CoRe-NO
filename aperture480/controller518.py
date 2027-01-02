"""Learn how far to recalibrate a waveform by predicting *recoverable* gains.

Fit the route on cross-fitted training-only nuisance estimates. Supervision is
the counterfactual error of the response after each correction. No operator
injection settings are used to predict a route, even at training time.
"""
from pathlib import Path
import torch
from torch import nn
import numpy as np
from stage import sha
from guard517 import feature,spectrum,avg
from closure import frame
import json

def records(d,n,device):
    data={}
    for j in range(4):
        src=d/str(j)
        p=src/'record.npz'
        meta=json.loads((src/'done.json').read_bytes())
        assert sha(p)==meta['hashes']['record.npz']
        with np.load(p)as f:
            assert np.array_equal(f['ids'],np.arange(j,n,4))
            for k in ('est','cost','weights','var'):
                a=torch.from_numpy(f[k]).to(device)
                if k not in data:data[k]=torch.empty(n,*a.shape[1:],device=device)
                data[k][j::4]=a
    return data

def shape_features(y):
    # Average effects across sensors with arbitrary scalar gains divided out.
    z=spectrum(y)
    smooth=frame(y.shape[-1],y.device)[1:25]
    proj=z@smooth.T
    return torch.cat((proj.mean(1),proj.std(1),proj.median(1).values),1)

def routing_features(model,y,rec):
    assert y.shape[1]==32
    est,cost=rec['est'],rec['cost']
    # Stability, neighboring offsets, held-out score, and conditional variance.
    t=feature(y,model,est,cost)
    v=rec['var']
    m=rec['weights']
    var=torch.cat([v.amax(1),v.mean(1),v.std(1)],1)
    return torch.cat((t,m,var.clamp_min(0.).sqrt(),shape_features(y)),1)

class Recalibrate(nn.Module):
    def __init__(self,n,width=80,outputs=4):
        super().__init__()
        self.register_buffer('mu',torch.zeros(1,n))
        self.register_buffer('std',torch.ones(1,n))
        self.layers=nn.Sequential(nn.Linear(n,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                                  nn.Linear(width,width),nn.SiLU(),nn.Linear(width,outputs))
    def standardize(self,x):
        self.mu.copy_(x.mean(0,keepdim=True))
        self.std.copy_(x.std(0,keepdim=True).clamp_min(.001))
    def forward(self,x):
        return self.layers(((x-self.mu)/self.std).clamp(-6.,6.))

def train_gate(x,cost,seed=25197,iterations=1200,objective='regress'):
    assert torch.isfinite(x).all()and torch.isfinite(cost).all()
    assert x.shape[0]==cost.shape[0]
    torch.manual_seed(seed)
    g=torch.Generator(device=x.device).manual_seed(seed)
    net=Recalibrate(x.size(1),outputs=cost.size(1)).to(x.device)
    net.standardize(x)
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.018)
    risk=(cost-cost.amin(1,keepdim=True))
    targets=(risk/.02).log1p()
    p=(-risk/.009).softmax(1)
    for j in range(iterations):
        ids=torch.randint(len(x),(512,),device=x.device,generator=g)
        z=net(x[ids])
        if objective=='regress':
            fit=torch.nn.functional.smooth_l1_loss(z,targets[ids],beta=.16)
        elif objective=='choice':
            fit=-(p[ids]*torch.log_softmax(-z,1)).sum(1).mean()
        else:raise ValueError(objective)
        opt.zero_grad(set_to_none=True)
        fit.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.param_groups[0]['lr']=.0016*max(.05,1.-j/iterations)
        opt.step()
    assert torch.isfinite(fit)
    return net.eval()

def responses(y,est):
    for i in range(4):
        yield avg(y,est,torch.nn.functional.one_hot(torch.full((len(y),),i,device=y.device,dtype=torch.long),4))
