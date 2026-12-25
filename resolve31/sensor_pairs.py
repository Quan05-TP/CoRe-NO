"""Exterior-only sensing for the known pool of velocity perturbations.

A pair's two histories are generated offline. A pilot-fixed layout is
chosen from the first four origins, when available. Report the other
four under the same, already frozen policy. Fixed designs share a total
count, not identical locations. A change in separation is not an
estimate of the RMSE gain of an estimator.
"""
from pathlib import Path
import numpy as np
import csv,json
from . import plan as A


def rms(a):
    return np.sqrt(np.mean(a*a,-1))


def measurements():
    sites=A.I.sites()
    array=A.I.arrays()[A.MODE]
    index=np.flatnonzero(sites[:,2]>=-4)
    grid=sites[index]
    fixed=np.searchsorted(index,array)
    assert np.array_equal(grid[fixed],sites[array])
    assert len(fixed)==75 and len(grid)==333
    assert (grid[:,2]<=0).all()
    assert not np.any(((grid[:,:2]>=5)&(grid[:,:2]<15)).all(1))
    return grid,fixed


def cases(root,indices,factor=2):
    grid,fixed=measurements()
    i,j,t=grid.T
    tables=[]
    for k in indices:
        with np.load(root/f"pairs{k}.npz")as f:
            seed=int(f["seed"])
            assert seed==3188500+47*k
            if not factor:a=f["pairs"][-1]
            amp=f["amplitudes"]
            side=int(f["side"])
            h=int(f["height"])
        if factor:
            with np.load(root/f"replay{k}_{factor}.npz")as f:
                assert int(f["index"])==k and int(f["factor"])==factor
                a=f["values"]
        assert a.shape==(2,2,len(amp),7,20,20)
        assert np.array_equal(a[0,:,:,0],a[1,:,:,0])
        x=a[:,:,:,4+t,i,j]
        y=(a[:,:,:,6]-a[:,:,:,5])[:,:,:,8:12,8:12].reshape(2,2,len(amp),16)
        for o in range(2):
            for l,rate in enumerate(amp):
                tables.append((dict(case=k,side=side,height=h,seed=seed,
                    view="HV"[o],velocity=rate,refine=factor),x[:,o,l],y[:,o,l]))
    return tables


def choose(dev):
    g,base=measurements()
    ix=np.array([x for _,x,_ in dev])
    y=np.array([y for _,_,y in dev])
    # Information contrast for two equal-prior, equal-noise Gaussian
    # hypotheses. Greedy locations have greater utility on unresolved
    # pairs. The score is a smooth, upper-bound proxy for a sign test.
    budget=np.array([1.e-4,1.e-3,1.e-2])
    signal=np.square(.5*(ix[:,0]-ix[:,1]))
    factor=np.exp(-.5*signal[:,:,None]/budget**2)
    w=rms(y[:,0]-y[:,1])/(rms(y[:,0])+rms(y[:,1])).clip(1.e-14)
    def gain(selected):
        before=np.prod(factor[:,selected],1)
        return ((w[:,None]*before)[:,None,:]*(1.-factor)).mean((0,2))
    def policy(snapshot=False):
        # Single replacements keep the first 16 pilot values. Earlier
        # readings at t=-4 have zero information in this construction.
        keep=list(base[:16])
        for j in range(59):
            joint=gain(keep)
            joint[keep]=-np.inf
            if snapshot:joint[g[:,2]!=0]=-np.inf
            keep.append(int(np.argmax(joint)))
        return np.asarray(keep)
    variance=np.var(ix.reshape(-1,len(g)),axis=0)
    variance[base[:16]]=-np.inf
    variance=np.concatenate([base[:16],np.argsort(-variance,kind="stable")[:59]])
    first=policy()
    assert first[16]not in base
    return {"fixed":base,"one":np.r_[base[:-1],first[16]],
            "four":np.r_[base[:-4],[k for k in first if k not in base][:4]],
            "pilotGreedy":first,"latest":policy(True),"variance":variance}


def random_designs(n=256):
    g,base=measurements()
    pool=np.setdiff1d(np.arange(len(g)),base[:16])
    generator=np.random.default_rng(781441)
    return np.stack([np.r_[base[:16],generator.choice(pool,len(base)-16,replace=False)]for i in range(n)])


def freeze(source,path):
    g,base=measurements()
    design=choose(cases(source,range(4)))
    assert path.is_file() is False
    for k,b in design.items():
        assert len(b)==len(np.unique(b))==75
        assert np.array_equal(base[:16],b[:16])
    p={k:g[b].tolist()for k,b in design.items()}
    path.write_bytes((json.dumps(p,sort_keys=True,indent=1)+"\n").encode("ascii"))
    print("first replacements",p["four"][-4:],flush=True)


def designs(path):
    g,base=measurements()
    j={tuple(p):k for k,p in enumerate(g)}
    q=json.loads(path.read_bytes())
    data={key:np.asarray([j[tuple(p)] for p in v]) for key,v in q.items()}
    assert np.array_equal(data["fixed"],base)
    for i in data.values():
        assert len(i)==len(np.unique(i))==75 and np.array_equal(i[:16],base[:16])
    return data


def row(item,ids,trial):
    meta,x,y=item
    h=.5*(x[0]-x[1])
    t=h[ids]
    peak=np.max(np.abs(t),-1)
    nd=np.linalg.norm(t,axis=-1)
    err=.5*rms(y[0]-y[1])
    base=rms(y).mean()
    # If max abs(delta)/2 <= tolerance, a common midpoint input exists.
    # For i.i.d. N(0,sigma^2) noise, the optimal sign error is Phi(-d).
    from scipy.special import ndtr
    return dict(**meta,design=trial,rms=rms(t).mean(),max=peak.mean(),
        distance=nd.mean(),reference=base,half=err,floor=err/max(base,1.e-15),
        ambiguous1e4=np.mean(peak<=1.e-4),ambiguous1e3=np.mean(peak<=1.e-3),
        ambiguous1e2=np.mean(peak<=1.e-2),signError1e4=ndtr(-nd/1.e-4).mean(),
        signError1e3=ndtr(-nd/1.e-3).mean(),signError1e2=ndtr(-nd/1.e-2).mean())


def report(path,layout,dest):
    arms=designs(layout)
    arms["random"]=random_designs()
    rows=[]
    for factor in (0,1,2,4):
        for item in cases(path,range(8 if factor!=4 else 1),factor):
            for name,ids in arms.items():rows.append(row(item,ids,name))
    with dest.open("w",encoding="ascii",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows
