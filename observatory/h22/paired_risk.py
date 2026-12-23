"""Two paired resampling regimes for an anonymous chosen rule and competing readers."""
import numpy as np
from . import outcomes as P

def rms(x):
    # Match the reduction order for a column-indexed target (F order)
    # and the same target minus a contiguous zero prediction (C order).
    u=np.ascontiguousarray(x,dtype=np.float64)
    return np.sqrt(np.mean(u*u,axis=-1))
def gain(a,b):return 100.*(1.-a/np.maximum(1.e-25,b))
def bands(x):
    return np.quantile(x,[.025,.975],axis=0).tolist()

def weights(rng,trials,n,resample=True):
    if not resample:return np.full((trials,n),1./n)
    return rng.multinomial(n,np.full(n,1./n),size=trials).astype(float)/n

def resample(cost,ws,wq):
    # Keep seed resampling common over all instances. Include all rows
    # from a selected cluster. Reduce all reader pairs in one matrix product.
    # cost [readers,seeds,clusters]
    m,s,n=cost.shape
    y=wq@cost.reshape(-1,n).T
    return np.einsum("bms,bs->bm",y.reshape(-1,m,s),ws)

def collapse(err,groups):
    return [err[...,groups[k]].mean(-1)for k in P.MAIN]

def compare(errors,titles,groups,champs,reps=10000,seed=759461):
    # First row is primary, remaining rows are opponents. No averaging
    # of forecasts or remapping by physical condition.
    if len(titles)!=len(errors) or len(errors)<2 or len(titles)!=len(set(titles)):
        raise ValueError("roster")
    costs=collapse(errors,groups)
    m,s=errors.shape[:2]
    stats={}
    matrix={}
    main=tuple(champs)
    for k,z in zip(P.MAIN,costs):
        by_seed=z.mean(-1)
        average=by_seed.mean(-1)
        best=int(1+average[1:].argmin())
        g=gain(by_seed[0],by_seed[1:].min(0))
        stats[k]=dict(estimate=float(gain(average[0],average[best])),rival=titles[best],
              rank=int(1+(average[1:]<average[0]).sum()),wins=int((g>0).sum()),
              own=float(average[0]),risk=float(average[best]),margins=g.tolist(),
              near=[titles[i]for i in np.argsort(average,kind="stable")[:5]],
              restricted={t:float(gain(average[0],average[titles.index(t)]))for t in main})
        matrix[k]=average.tolist()
    stats["macro"]=dict(estimate=float(np.dot(P.MASS,[stats[k]["estimate"]for k in P.MAIN])),
              average=float(np.mean([stats[k]["estimate"]for k in P.MAIN])))
    cases=("fixed","joint")
    for kind in cases:
        rng=np.random.default_rng(seed)
        ws=weights(np.random.default_rng(seed+37),reps,s,kind=="joint")
        scores=[]
        for k,cell in zip(P.MAIN,costs):
            w=weights(rng,reps,cell.shape[-1])
            raw=np.concatenate([resample(cell,ws[a:a+256],w[a:a+256])for a in range(0,reps,256)])
            z=gain(raw[:,0],raw[:,1:].min(1))
            scores.append(z)
            stats[k][kind]=bands(z)
        A=np.stack(scores,1)
        stats["macro"][kind]=bands(A@P.MASS)
        stats["macro"]["average_"+kind]=bands(A.mean(1))
    for k in (*P.MAIN,"macro"):
        q=stats[k]
        q["stable"]=bool(q["estimate"]>0 and min(q[t][0]for t in cases)>0
                     and (k=="macro"or q["wins"]==s))
    stats["passes"]=all(stats[k]["stable"]for k in (*P.MAIN,"macro"))
    return dict(stats=stats,titles=titles,means=matrix,reps=reps)
