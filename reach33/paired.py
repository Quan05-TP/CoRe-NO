"""Conditional paired bootstrap for H29 development. No model nomination."""
import numpy as np
from .replicate import G,D,REPEAT,study

CONTRASTS=dict(Transport=("Direct","NoClock","NoDistance","NoResidual","H31LiftNative",
               "H31SymWide","H31March","Regress"),
               Pencil=("PlainDirect","Skip","Permute","Read","Timeless","NoFront","Regress"))


def losses(root,older):
    cache={}
    counts={}
    for label,(x,y),g in G.released(older):
        _,ix=np.unique(g,return_inverse=True)
        w=np.eye(ix.max()+1)[ix]
        cache[label]=(y,w)
        counts[label]=w.sum(0)
    rows={}
    for folder in ("trials","modes","recheck"):
        for f in sorted((root/folder).glob("*.npz")):
            k,s=f.stem.split("_")
            if k not in REPEAT:continue
            with np.load(f,allow_pickle=False)as z:
                for b in ("time","fixed"):
                    for label,(y,w) in cache.items():
                        pred=z[b+"Released"+label][:,:16]
                        err=G.rms((pred-y).astype(float))
                        rows[b,label,k,int(s)]=err@w
    return rows,counts


def score(root,older,dest,draws=10000):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        costs,n=losses(root,older)
        rng=np.random.default_rng(339808)
        seeds=study.SEEDS
        sample=rng.multinomial(3,[1./3]*3,draws).astype(float)
        result=[]
        for label,cases in n.items():
            count=len(cases)
            blocks=rng.multinomial(count,[1./count]*count,draws).astype(float)
            for b in ("time","fixed"):
                direct={}
                sim={}
                for k in REPEAT:
                    a=np.stack([costs[b,label,k,s]for s in seeds])
                    direct[k]=a.sum(1)
                    sim[k]=((blocks@a.T)*sample).sum(1)
                for k,choices in CONTRASTS.items():
                    for rival in choices+("bestOther",):
                        opt=[v for v in REPEAT if v!=k] if rival=="bestOther" else [rival]
                        winner=min(opt,key=lambda j:direct[j].mean())
                        observed=100.*(1.-direct[k].mean()/direct[winner].mean())
                        draws0=100.*(1.-sim[k]/np.min([sim[j]for j in opt],axis=0))
                        lo,hi=np.quantile(draws0,[.025,.975])
                        row=dict(model=k,against=rival,budget=b,panel=label,clusters=count,
                          winner=winner,gain=observed,lower=lo,upper=hi,
                          positive=int((direct[k]<direct[winner]).sum()),draws=draws)
                        result.append(row)
        G.save(dest,result)
    return result
