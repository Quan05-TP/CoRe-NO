"""Separate posterior movement from gain due to new observations."""
from pathlib import Path
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from aperture32 import gaussian as G
from relay35 import source as S, replay as R
from . import risk_pilot as P


@torch.no_grad()
def measure(net,x):
    p,q=net(x)
    core=net.core
    select=lambda a:a.index_select(-1,core)
    if net.kind.startswith("Branch"):
        scale,prior,_,nll,offset,mass,width,source,sign,gain=q
        # How far does the center of the conditional mixture move?
        info=gain.mean(1)
        density=nll.mean((1,2))
        a=select(offset)
        m=(mass.unsqueeze(-2)@a).squeeze(-2)
        energy=m.square().mean((1,2))
        spread=(mass*(a-m.unsqueeze(-2)).square().mean(-1)).sum(-1).mean(1)
        signal=energy/(energy+spread+.00001)
        forecast=-density
    else:
        scale,prior,views,frame,nll,stat,score,z=q
        info=z.square().mean((1,2))
        density=nll
        signal=stat[:,0].sigmoid()
        forecast=stat[:,6]
    update=select((p-prior)/scale.clamp_min(1.e-9))
    length=update.square().mean(1).sqrt()
    return select(p)/40.,select(prior)/40.,torch.stack((info,signal,forecast,length),1)


def auc(v,s):
    rows=np.argsort(s)
    a=s[rows]
    rank=.5*(np.searchsorted(a,s,"left")+np.searchsorted(a,s,"right")+1)
    n=v.sum()
    return (rank[v].sum()-.5*n*(n+1))/max(1,n*(len(v)-n)) if 0<n<len(v) else ""


def assess(name,budget,panel,target,final,base,confidence):
    y=target.astype(float)
    gain=G.rms(y-base)-G.rms(y-final)
    event=gain>0.
    norms=G.rms(y)
    scale=norms.mean()
    d=G.rms(final-base)
    scores=dict(model=name,budget=budget,panel=panel,n=len(y),
         prior=G.stats(y,base)["skill"],skill=G.stats(y,final)["skill"],
         gain=100.*gain.mean()/scale,win=event.mean(),motion=d.mean()/scale,
         optimal=100.*np.maximum(gain,0.).mean()/scale)
    for j,key in enumerate(("surprise","signal","predicted","amplitude")):
        s=confidence[:,j]
        top=s>=np.median(s)
        scores[key+"AUC"]=auc(event,s)
        scores[key+"Gain"]=100.*gain[top].mean()/norms[top].mean()
    return scores


def run(args,c30,dest,models,folder,seed=3509681):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cases=list(R.released(args,c30))
        keys,idx,x,y,g=P.settings(args,"Check",136)
        cases.extend([("S"+k,x[idx==i],y[idx==i]) for i,k in enumerate(keys)])
        z=torch.tensor(np.concatenate([u for k,u,v in cases]))
        y=np.concatenate([v for k,u,v in cases])[:,S.D.I.CORE]
        ptr=np.cumsum([0]+[len(a)for k,a,b in cases])
        rows=[]
        for k in models:
            for b,net in R.load(args[0]/folder,k,seed):
                p,a,q=[torch.cat(w).numpy()for w in zip(*(measure(net,h) for h in z.split(256)))]
                assert all(np.isfinite(u).all()for u in (p,a,q))
                for i,(name,_,__)in enumerate(cases):
                    s=slice(ptr[i],ptr[i+1])
                    rows.append(assess(k,b,name,y[s],p[s],a[s],q[s]))
                print(k,b,*[round(float(z["gain"]),2)for z in rows[-len(cases):][:15]],flush=True)
    G.save(Path(dest),rows)
