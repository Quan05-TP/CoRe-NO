"""Analysis of numerical development integrations only. No official test data."""
from pathlib import Path
import numpy as np
import sys
from .localcheck import SEEDS,CANDIDATES,ACTIONS
from . import score as D
from continuum25 import geometry as G


def rms(v):
    return G.rms(v)


def hold_ratio(v,r):
    return G.points(v.mean(),r.mean())


def bootstrap(ids,loss,draws=10000):
    # Paired resampling of initial conditions as blocks, then seeds.
    group=np.unique(ids,return_inverse=True)[1].ravel()
    n=group.max()+1
    assert np.unique(np.bincount(group)).size==1
    seeds,k=loss.shape[0],loss.shape[-1]
    blocks=np.zeros((n,seeds,k),float)
    np.add.at(blocks,group,loss.transpose(1,0,2))
    blocks/=np.bincount(group)[:,None,None]
    m=blocks.reshape(n*seeds,k)
    a=np.random.default_rng(810230)
    b=np.random.default_rng(179901)
    draws_out=[]
    for i in range(0,draws,192):
        j=min(draws-i,192)
        u=D.B.multiplicity(a,n,j)
        v=D.B.multiplicity(b,seeds,j)
        draws_out.append((u[:,:,None]*v[:,None]).reshape(j,-1)@m/(n*seeds))
    summary=loss.mean((0,1))
    np.testing.assert_allclose(summary,blocks.mean((0,1)),rtol=1.e-11)
    return np.vstack([summary,loss.mean(1),*draws_out])


def collapse(directory,seed,model):
    with np.load(directory/f"{seed}_{model}.npz",allow_pickle=False)as z:
        return np.stack([z[k].astype(float)for k in ("network",*ACTIONS)],1)


def summarize(directory,out):
    with np.load(directory/"targets.npz",allow_pickle=False)as z:
        y=z["y"].astype(float)
        g,w,k=(z[j]for j in ("group","wide","band"))
    assert y.shape==(9152,16) and len(np.unique(g))==2288
    assert np.array_equal(np.bincount(g),np.full(2288,4))
    groups=[("sound",w<2),("narrow",w==0),("wide",w==1),("thermal",w>=2),
            ("base",w==2),("larger",w==3)]
    for i in range(5):groups.append(("band"+str(i),(w<2)&(k==i)))
    for i in range(4):groups.append(("warm"+str(i),(w>=2)&(k==i)))
    models=[np.stack([collapse(directory,s,m)for s in SEEDS])for m in CANDIDATES]
    vals=np.concatenate(models,axis=2)
    keys=[name+"."+s for name in CANDIDATES for s in ("network",*ACTIONS)]
    assert np.isfinite(vals).all()
    for i in ("NoNet","Ray","Before","Convective","Interpolate","Profile"):
        j=keys.index(CANDIDATES[0]+"."+i)
        z=keys.index(CANDIDATES[1]+"."+i)
        np.testing.assert_allclose(vals[:,:,j],vals[:,:,z],rtol=1.e-6,atol=1.e-10)
    target=y[None,:,None]
    loss=rms(vals-target)
    hold=rms(y)
    dot=D.alignment(vals,target)
    mag=rms(vals)
    rows=[]; paired=[]
    for name,mask in groups:
        assert hold[mask].mean()>0.
        n=len(np.unique(g[mask]))
        err=loss[:,mask]
        rm=hold[mask]
        ref=np.broadcast_to(rm[None,:,None],(len(SEEDS),len(rm),1))
        u=bootstrap(g[mask],np.concatenate([err,ref],2))
        for j,key in enumerate(keys):
            skill=G.points(u[:,j],u[:,-1])
            low,high=np.percentile(skill[4:],(2.5,97.5))
            delta=dot[:,mask,j]
            rows.append(dict(panel=name,method=key,n=n,cases=len(rm),
                skill=skill[0],lo=low,hi=high,minSeed=skill[1:4].min(),maxSeed=skill[1:4].max(),
                cosine=delta.mean(),positive=(delta>0.).mean(),
                event=(err[:,:,j]<rm).mean(),scale=mag[:,mask,j].mean()/rm.mean(),
                error=err[:,:,j].mean(),hold=rm.mean()))
        for left,right in [("DynamicCouple.Model",k)for k in keys[2:]]+[
                ("DynamicCouple.network","SymWide.network"),
                ("DynamicCouple.Ray","DynamicCouple.Before"),
                ("DynamicCouple.Profile","DynamicCouple.Convective")]:
            change=G.points(u[:,keys.index(left)],u[:,keys.index(right)])
            lo,hi=np.percentile(change[4:],(2.5,97.5))
            paired.append(dict(panel=name,left=left,right=right,reduction=change[0],
                lo=lo,hi=hi,minSeed=change[1:4].min(),wins=(change[1:4]>0.).sum()))
    G.table(out/"local_prediction.csv",rows)
    G.table(out/"local_paired.csv",paired)
    print("checked",len(rows),len(paired),flush=True)


if __name__=="__main__":
    summarize(*map(Path,sys.argv[1:]))
