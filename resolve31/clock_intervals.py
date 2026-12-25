"""Uncertainty of paired changes across clocks for the fixed four methods.

Resample simulation units within warm-up strata, jointly across
orientations and cadences. Average the three tested seeds without
pretending they are independent test cases.
"""
import numpy as np
from . import cadence as G


def clocks(root,key,draws=10000):
    data=np.load(root/(key+".npz"))
    y=data["values"][...,75+G.A.I.CORE].astype(float)
    base=G.rms(y)
    n=len(y)
    rng=np.random.default_rng(66019)
    k,group=np.unique(data["ages"],return_inverse=True)
    mult=np.empty((draws,n))
    for j in range(len(k)):
        index=np.flatnonzero(group==j)
        mult[:,index]=rng.multinomial(len(index),[1./len(index)]*len(index),size=draws)
    count=np.concatenate([np.ones((1,n)),mult],0)
    score={}
    def skill(v):
        pooled=v.reshape(n,4,2,2).mean(-1).reshape(n,-1)
        null=base.reshape(n,4,2,2).mean(-1).reshape(n,-1)
        return 100.*(1.-(count@pooled)/(count@null)).reshape(len(count),4,2)
    for k in ("March","MarchFrozen","MarchInstant","LiftNative"):
        values=[]
        for seed in G.P.SEEDS:
            with np.load(root/(key+k+str(seed)+".npz"))as f:
                z=[G.rms(y-f[p].reshape(y.shape)) for p in ("full","direct")]
                values.append(z)
        for j,name in enumerate((k,k+".network")):
            score[name]=skill(np.mean(np.array(values)[:,j],0))
    primary=score["March"]
    result={}
    for i,step in enumerate(data["intervals"]):
        for j,orientation in enumerate("HV"):
            a=primary[:,i,j]
            name=orientation+str(step)
            result[name,"Hold"]=a
            result[name,"otherView"]=a-primary[:,i,1-j]
            result[name,"spacing0125"]=a-primary[:,1,j]
            for tag,v in score.items():
                if tag!="March":result[name,tag]=a-v[:,i,j]
    for (panel,rival),v in result.items():
        lo,hi=np.quantile(v[1:],[.025,.975])
        yield dict(trial=key,panel=panel,against=rival,units=n,gain=v[0],lo=lo,hi=hi)


def run(root,dest):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        rows=[q for k in ("clock1","clock2")for q in clocks(root,k)]
    G.save(dest,rows)
