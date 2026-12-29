"""Off-grid phase failure and agreement outside the fitted hypothesis class."""
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from reach53.aperture import design,GAPS,CORE
from reach53.frontier_train import restore
from .fit import model,check
from .crossfit import Cross,solve,amplitude,RULES
from .diagnostic import HISTORY,refetch,centered,norm
from .registry import CTRL,table
from .challenge import TAGS,WORLDS


def simulate(g,i,law,n=512):
    seed=17070+101*g+i
    rng=np.random.default_rng(seed)
    m={"free":1,"pair":2,"ten":10,"driven":3,"rough":1}[law]
    k=rng.uniform(.09,1.23,size=(n,m))
    a=rng.uniform(-np.pi,np.pi,size=(n,m))
    speed=rng.uniform(.25,1.95,size=(n,1))
    omega=speed*k
    coeff=rng.normal(size=(n,m))
    phase=rng.uniform(-np.pi,np.pi,size=(n,m))
    plan=design(g)[i]
    def field(xy,t):
        d=np.einsum("nmk,pk->nmp",np.stack((k*np.cos(a),k*np.sin(a)),2),xy+.5)
        z=d-omega[:,:,None]*t+phase[:,:,None]
        if law=="driven":z=z+.15*np.sin(.8*d)*t
        return (np.cos(z)*coeff[:,:,None]).sum(1)
    y=field(np.asarray(CORE),0)-field(np.asarray(CORE),-1)
    value=field(plan[:,:2],plan[:,2])
    if law=="rough":value+=rng.normal(size=value.shape)*.06
    return np.column_stack([value,np.full(n,GAPS.index(g)*6+i),np.full(n,1.)]).astype("f"),y


@torch.no_grad()
def stats(net,op,x,y):
    pred=[]
    info=[]
    for a in torch.tensor(x).float().split(128):
        f,r=solve(net,op,a)
        pred.append(f.double().numpy())
        info.append(r.double().numpy())
    f=np.concatenate(pred)
    z=np.concatenate(info)
    assert np.isfinite(f).all() and np.isfinite(z).all()
    loss=norm(centered(f-y[:,None]))
    raw=norm(f-y[:,None])
    total=norm(centered(y)).sum()
    out={}
    for j,k in enumerate(RULES):
        keep=z[:,0]>.05
        gain=loss[:,3]-loss[:,j]
        out[k]=dict(risk=loss[:,j].sum()/total,full=raw[:,j].sum()/norm(y).sum(),
                    weight=z[:,0].mean(),used=keep.mean(),gain=gain.sum()/total,
                    benefit=gain.clip(min=0).sum()/total,harm=(-gain).clip(min=0).sum()/total)
    return out


def run(home,dest,slot):
    configure()
    _,f=check(home/CTRL,slot,"Gradient")
    net=restore(model("Gradient"),f,"time","cpu")
    rows=[]
    def one(name,g,i,q):
        for rule,s in q.items():
            rows.append(dict(benchmark=name,slot=slot,gap=g,action=i,method=rule,**s))
        print(name,g,i,round(q["Guard"]["risk"],6),round(q["NoPhase"]["risk"],6),
              round(q["Guard"]["weight"],6),flush=True)
    if slot in (0,1,2):
        op=Cross(14,0)
        for name in HISTORY:
            _,v,y=refetch(home,name)
            one(name,14,0,stats(net,op,v[2,:,0],y))
    else:
        # Same seed across all secondary scenarios, only action varies.
        _,f=check(home/CTRL,0,"Gradient")
        net=restore(model("Gradient"),f,"time","cpu")
        for g in GAPS:
            for i in range(6):
                if (6*GAPS.index(g)+i)%5!=slot-3:continue
                op=Cross(g,i)
                for law in ("free","pair","ten","driven","rough"):
                    x,y=simulate(g,i,law)
                    one(law,g,i,stats(net,op,x,y))
    table(dest/f"trial{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[3]),Path(sys.argv[1]),int(sys.argv[2]))
