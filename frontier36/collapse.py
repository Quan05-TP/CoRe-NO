"""Measure survival of joint hypotheses before and after a new reading."""
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from relay35 import replay as R
from . import risk_pilot as P
from aperture32 import gaussian as G


@torch.no_grad()
def values(net,x):
    h,obs,sign,t=net.features(x)
    joint,mean,diag,lower,logit,radius=net.joint(h)
    v,inside=joint.split((8,160),-1)
    a=logit.log_softmax(-1)
    prior=a.exp()
    e=(obs-mean).unsqueeze(-2)-v
    w=e*diag.unsqueeze(-2)+e@lower.transpose(-1,-2)
    posterior=(a-.5*w.square().sum(-1)).softmax(-1)
    delta=posterior-prior
    tv=.5*delta.abs().sum(-1)
    n=prior.square().sum(-1).reciprocal()
    after=posterior.square().sum(-1).reciprocal()
    center=inside.index_select(3,net.core)
    def variation(y):return (y.square().mean(-1)*prior).sum(-1).sqrt()
    hidden=variation(center)
    seen=variation(v)
    move=(delta.unsqueeze(-2)@center).squeeze(-2).square().mean(-1).sqrt()
    return torch.stack((n,after,prior.max(-1).values,tv,seen,hidden,move),-1).mean(1)


def run(args,c30,dest,keys,device="cpu",folder="branch",seed=3509681):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cases=list(R.released(args,c30))
        labels,idx,x,y,g=P.settings(args,"Check",80)
        cases.extend([("S"+k,x[idx==i],y[idx==i])for i,k in enumerate(labels)])
        a=torch.as_tensor(np.concatenate([v for n,v,w in cases]),device=device)
        ptr=np.cumsum([0]+[len(v)for n,v,w in cases])
        fields=("prior","posterior","peak","variation","seen","hidden","move")
        rows=[]
        for k in keys:
            for budget,net in R.load(args[0]/folder,k,seed):
                net=net.to(device)
                z=torch.cat([values(net,u)for u in a.split(256)]).cpu().numpy()
                for i,(panel,v,y)in enumerate(cases):
                    obs=z[ptr[i]:ptr[i+1]]
                    summary=dict(zip(fields,obs.mean(0)))
                    rows.append(dict(model=k,budget=budget,panel=panel,**summary))
                print(k,budget,np.round(z.mean(0),5),flush=True)
    G.save(dest,rows)
