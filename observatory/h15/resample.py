"""Paired inference, reselect the best challenger in each resample.

The independent units can be crossed. Selecting a low risk family based on
the point estimate alone would ignore uncertainty in which challenger is
strongest. This module performs the competition over all draws, with
identical weights for every model and configuration in each draw.
"""
import numpy as np

REPS=10000
def ratio(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return 100*(1-a/np.maximum(b,1.e-30))

def bounds(draw):
    return list(map(float,np.percentile(draw,[2.5,97.5])))

def macro(values):
    return float(np.mean(values))

def weights(ids,reps,rng):
    unique,labels,counts=np.unique(ids,return_index=False,return_inverse=True,return_counts=True)
    k=len(unique)
    x=rng.multinomial(k,np.ones(k)/k,size=reps)
    return x[:,labels.ravel()]/(counts[labels.ravel()]*k)

def pressure_weights(blocks,reps,rng):
    result=np.zeros((reps,len(blocks)),float)
    for k in np.unique(blocks):
        ids=np.flatnonzero(blocks==k)
        result[:,ids]=weights(ids,reps,rng)*len(ids)/len(blocks)
    return result

def paired_weights(kind,blocks,starts,scheme,reps=REPS):
    # No two estimates of the same training seed get different seed weights.
    cols=len(blocks)
    if scheme=="naive":
        W=weights(np.arange(cols),reps,np.random.default_rng(712009+cols))
    elif kind=="thermal":
        Ra=weights(blocks,reps,np.random.default_rng(34100))
        Init=weights(starts,reps,np.random.default_rng(65013+cols))
        if scheme=="parameters":W=Ra
        elif scheme=="cross":W=Ra*Init*cols
        elif scheme=="trajectory":W=Init
        else:raise ValueError(scheme)
    else:W=pressure_weights(blocks,reps,np.random.default_rng(82107+cols))
    np.testing.assert_allclose(W.sum(1),np.ones(reps),atol=1.e-9)
    return W

def reduce(risks,blocks,starts,kind,scheme,reps=REPS):
    # risks [method, seed, trajectory]
    m,s,n=risks.shape
    if len(blocks)!=n or len(starts)!=n:raise ValueError("wrong sampling unit")
    W=paired_weights(kind,blocks,starts,scheme,reps)
    Z=weights(np.arange(s),reps,np.random.default_rng(76519))
    # Mix seeds after pooling across identical resampled trajectories.
    frozen=[]
    crossed=[]
    for i in range(0,reps,512):
        g=(risks.reshape(m*s,n)@W[i:i+512].T).reshape(m,s,-1)
        frozen.append(g.mean(1))
        crossed.append(np.einsum("msr,rs->mr",g,Z[i:i+512]))
    return np.concatenate(frozen,1),np.concatenate(crossed,1)

def result(x,anchor,ids,labels):
    j=ids[np.argmin(x[ids].mean((1,2)))]
    arm=x[anchor].mean(1)
    rival=x[ids].mean(2).min(0)
    return dict(opponent=labels[j],risk=float(arm.mean()),other=float(x[j].mean()),
                gain=float(ratio(arm.mean(),x[j].mean())),wins=int((arm<rival).sum()),
                fixed_wins=int((arm<x[j].mean(1)).sum()),
                seed_gain=ratio(arm,rival).tolist(),
                fixed_seed_gain=ratio(arm,x[j].mean(1)).tolist())

def tournament(risk,groups,kind,blocks,starts,reps=REPS):
    labels=list(risk)
    M=np.stack([risk[label]for label in labels]).astype(float,copy=False)
    assert np.isfinite(M).all()and (M>=0).all()
    index={k:j for j,k in enumerate(labels)}
    cases={}
    scores={}
    for name,(point,other)in groups.items():
        assert point not in other and len(other)>0
        ids=[index[s]for s in other]
        anchor=index[point]
        cases[name]=(anchor,ids)
        scores[name]=dict(method=point,competitors=len(other),**result(M,anchor,ids,labels))
    draws={}
    for scheme in (("trajectory","parameters","cross")if kind=="thermal" else ("trajectory",)):
        f,q=reduce(M,blocks,starts,kind,scheme,reps)
        for name,(anchor,ids)in cases.items():
            for key,x in [(scheme,f),(scheme+"_seed",q)]:
                arr=ratio(x[anchor],x[ids].min(0))
                scores[name][key]=bounds(arr)
                draws[name,key]=arr
    for name,r in scores.items():
        lower=min(r[k][0] for key,k in draws if key==name)
        r["min_lower"]=float(lower)
        r["stable"]=bool(r["wins"]==M.shape[1]and lower>0. and r["gain"]>0.)
    return scores,draws

def combine(results):
    (a,U),(b,V)=results
    table={}
    for name in sorted(a.keys()&b.keys()):
        item=dict(gain=macro([a[name]["gain"],b[name]["gain"]]),
                 systems_won=int(a[name]["stable"])+int(b[name]["stable"]))
        for k in ("trajectory","trajectory_seed","parameters","parameters_seed","cross","cross_seed"):
            j="trajectory_seed"if k.endswith("_seed")else"trajectory"
            item[k]=bounds(.5*(U[name,j]+V[name,k]))
        table[name]=item
    return table
