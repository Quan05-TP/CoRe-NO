"""Shared scoring of clock interventions and historical reference cases."""
from pathlib import Path
import csv
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import pilot as P,staging as S,transfer as U,explore as E
from . import development as X,plan as A
from escape30 import stage,curriculum,laws
from continuum25 import calibrate as C


def rms(a):
    return np.square(a).mean(-1)**.5


def align(a,b):
    return (a*b).mean(-1)/(rms(a)*rms(b)).clip(1.e-24)


def features(x,y):
    # Two lateral flanks with four full histories.
    loc=A.I.sites()[A.I.arrays()[A.MODE]]
    i=np.flatnonzero((loc[:,2]==0)&((loc[:,1]<=4)|(loc[:,1]>=15)))
    idmap={tuple(k):j for j,k in enumerate(loc)}
    ids=np.array([[idmap[tuple(row-[0,0,t])]for row in loc[i]]for t in (3,2,1,0)])
    v=x[:,ids]
    step=np.diff(v,axis=1)
    inc=step[:,-1]
    temporal=rms(inc)
    level=rms(x-x.mean(1,keepdims=True))
    diff=rms(v[:,-1]-v[:,-1].mean(1,keepdims=True))
    return dict(level=level,temporal=temporal,ratio=temporal/diff.clip(1.e-12),
            turn=align(inc,step[:,-2]),bend=rms(inc-step[:,-2])/temporal.clip(1.e-12),
            depth=rms(y)/temporal.clip(1.e-12),
            mean=rms(y[:,:1]*0.+y.mean(1,keepdims=True))/rms(y).clip(1.e-12))


def evaluate(folder,x,readers=("March","MarchFrozen","MarchInstant","LiftNative"),seeds=P.SEEDS):
    torch.set_num_threads(1)
    with threadpool_limits(1),curriculum.exact(),torch.no_grad():
        inp=torch.as_tensor(x,device="cuda",dtype=torch.float32)
        raw=laws.make(A.MODE,"cuda",samples=(65536,32768),cheap=True)
        dictionary=E.dictionary(folder)
        bank=raw,S.atlas.prepare(*X.read(folder,"memory")),S.carrier.init(A.MODE,"cuda"),dictionary
        h=S.context(inp,bank)
        train,cal,other,_=E.W.data(folder)
        del other
        a,b,r=E.extend(cal,dictionary)
        z,y,f=E.extend(train,dictionary)
        for key in readers:
            for seed in seeds:
                net=P.restore(folder/"plates",seed,key)
                lib=U.fit(stage.fields(net,z)[2],f,y,U.MODE)
                ua,la,da,_=S.resolve(net,a,r,lib,U.MODE)
                model=S.calibrate(a,C.core(ua),la,b,da,r[0])
                p,q,d,_=S.resolve(net,inp,h,lib,U.MODE)
                pred=C.core(p).double()
                prob,shade,_,freq=S.chance(model,inp,pred,q,d,h[0])
                yield key,seed,dict(direct=d[:,:16].cpu().numpy(),full=pred.cpu().numpy(),
                    prob=prob[:,0].cpu().numpy(),shade=shade[:,0].cpu().numpy(),
                    rate=float(freq[0]),diagnostics=d.cpu().numpy())
                print("done",key,seed,flush=True)


def save(dest,rows):
    with dest.open("w",encoding="ascii",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def stats(y,z):
    ref=rms(y)
    u=z["full"]
    err=rms(u-y)
    d=z["direct"]
    return dict(hold=ref.mean(),skill=100.*(1.-err.mean()/ref.mean()),
         direct=100.*(1.-rms(d-y).mean()/ref.mean()),
         cosine=align(y,u).mean(),amplitude=rms(u).mean()/ref.mean(),
         freq=z["rate"],predicted=z["prob"].mean(),wins=(err<ref).mean(),
         Brier=np.square((err<ref)-z["prob"]).mean(),
         source=np.square((err<ref)-z["rate"]).mean(),
         shade=np.square((err<ref)-z["shade"]).mean())


def table(x,y,panels,results,dest):
    metrics=features(x.astype(float),y.astype(float))
    rows=[]
    for k,seed,z in results:
        for label,s in panels:
            a={t:u[s] if type(u)==np.ndarray else u for t,u in z.items()}
            rows.append(dict(model=k,seed=seed,panel=label,cases=int(s.sum()),
                             **{q:np.median(v[s])for q,v in metrics.items()},
                             **stats(y[s].astype(float),a)))
    save(dest,rows)
    return rows


def run(folder,source,dest,store=None):
    data=np.load(source)
    v=data["values"]
    x=v[...,:75].reshape(-1,75)
    y=v[...,75+A.I.CORE].reshape(-1,16)
    layout=np.indices(v.shape[:3]).reshape(3,-1)
    horizontal=layout[2]<2
    panels=[]
    for i,step in enumerate(data["intervals"]):
        for label,condition in (("H",horizontal),("V",~horizontal)):
            panels.append((label+str(step),(layout[1]==i)&condition))
    def answers():
        for key,seed,z in evaluate(folder,x):
            if store is not None:
                np.savez(store/(source.stem+key+str(seed)+".npz"),**z)
            yield key,seed,z
    return table(x,y,panels,answers(),dest)
