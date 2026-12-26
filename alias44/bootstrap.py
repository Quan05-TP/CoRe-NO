"""Two-way paired sampling in the predeclared experiment.

Seed vectors are shared across panels. A single cluster weight table is
used for both snapshots, every reader and every replay of a given panel.
Quantities for singletons are descriptive, even if seed-only intervals
look narrow. No undefined gain can pass.
"""
import numpy as np
from threadpoolctl import threadpool_limits
from . import protocol as A,scoring as S

FIRST=9
N=FIRST+A.DRAWS
IDS={key:[S.POS[t]for t in group]for key,group in S.POOLS.items()}
LEADERS=("practical","same","study","fixed","adaptive","single","ablation","trace","stack","hold")
assert set(IDS)==set(LEADERS)


def divide(a,b):
    return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=np.asarray(b)!=0.)


def gain(a,b):
    return 100.*(1.-divide(a,b))


def draw(generator,n):
    a=generator.multinomial(n,np.full(n,1./n),size=A.DRAWS)
    assert a.shape==(A.DRAWS,n)and (a.sum(1)==n).all()
    return a


def unit(a):
    return divide(a,a[...,S.HOLD:S.HOLD+1])


def sample(x,seeds,groups,batch=256):
    # Cluster sums are sufficient for a ratio of two means, even with
    # different numbers of trajectories in each cluster. Cancel the
    # common count before normalization, without equalizing cluster sizes.
    s,m,g=x.shape
    assert s==8 and m==S.H and groups.shape==(A.DRAWS,g)
    assert seeds.shape==(A.DRAWS,s)and np.isfinite(x).all()
    r=np.empty((N,m))
    r[1:FIRST]=x.sum(2)
    r[0]=r[1:FIRST].mean(0)
    mat=np.ascontiguousarray(x.transpose(0,2,1)).reshape(s*g,m)
    for j in range(0,A.DRAWS,batch):
        w=seeds[j:j+batch,:,None]*groups[j:j+batch,None,:]
        r[FIRST+j:FIRST+j+len(w)]=(w.reshape(-1,s*g).astype(float)@mat)/s
    assert np.allclose(r[:,S.HOLD],np.r_[np.full(FIRST,r[0,S.HOLD]),groups@x[0,S.HOLD]],rtol=1.e-11,atol=0.)
    return unit(r)


def compare(x,ref):
    z=gain(x,ref)
    assert z.shape==(N,)
    u=z[FIRST:]
    lo,hi=np.percentile(u,[2.5,97.5])
    a=z[1:FIRST]
    wins=int((a>0.).sum())
    return dict(risk=x[0],ref=ref[0],gain=z[0],lo=lo,hi=hi,positive=wins,
                worst=a.min(),best=a.max(),undefined=int((~np.isfinite(u)).sum()),
                pass95=int(wins==8 and z[0]>0 and lo>0.))


def best(x,ids):
    subset=x[:,ids]
    label=S.ALL[ids[subset[0].argmin()]]if np.isfinite(subset[0]).all()else ""
    return label,subset.min(1)


def minima(x):
    return {k:best(x,ids)for k,ids in IDS.items()}


def average(seq):
    a=seq[0].copy()
    for b in seq[1:]:a+=b
    return a/len(seq)


def decision(x,winners,meta,how,put):
    a=x[:,S.MAIN]
    for group in LEADERS:
        winner,ref=winners[group]
        vs=dict(**meta,rule=how,pool=group,winner=winner)
        stats=compare(a,ref)
        put("envelopes",dict(**vs,**stats))
        for i,s in enumerate(A.SEEDS,1):
            put("seed_envelopes",dict(**vs,seed=s,risk=a[i],ref=ref[i],gain=gain(a[i],ref[i])))
    if how=="common":return
    for j,method in enumerate(S.ALL):
        b=x[:,j]
        put("paired",dict(**meta,method=method,**compare(a,b)))
        for i,s in enumerate(A.SEEDS,1):
            put("seed_risk",dict(**meta,seed=s,method=method,risk=b[i]))


def detail(sums,counts,meta,put):
    a=sums.mean(0)
    assert len(counts)==a.shape[1]
    targets=("practical","same","study")
    # Preselect competitors on panel means for unit diagnostics.
    point=unit(a.sum(1,keepdims=True).T)
    leaders=minima(point)
    for j,n in enumerate(counts):
        v=a[:,j]
        h=v[S.HOLD]
        w=v[S.MAIN]
        rec=dict(**meta,group=j,windows=int(n),error=w/n,hold=h/n,skill=gain(w,h))
        for label in targets:
            peer=leaders[label][0]
            raw=v[S.POS[peer]]if peer else np.nan
            rec[label]=peer
            rec[label+"Error"]=raw/n
            rec[label+"Gain"]=gain(w,raw)
        put("units",rec)
        if len(counts)==1:continue
        z=unit(np.delete(a,j,axis=1).sum(1)[None])
        for label in targets:
            k,b=best(z,IDS[label])
            q=z[0,S.MAIN]
            put("leave",dict(**meta,omit=j,pool=label,winner=k,risk=q,ref=b[0],gain=gain(q,b[0])))


def evaluate(index,blocks,put):
    # Reset the integer generator per budget so both use identical draws.
    with threadpool_limits(2):
        for b,clock in enumerate(A.CLOCKS):
            gen=np.random.default_rng(A.BSS)
            seeds=draw(gen,8)
            shared=None
            values={}
            winners={}
            for j,(name,g)in enumerate(zip(A.PANELS,A.GROUPS)):
                lo,hi=index.starts[j:j+2]
                sums=blocks["cluster"][b,:,:,lo:hi]
                meta=dict(clock=clock,panel=name,replicated=int(g>1))
                if j<2:shared=draw(gen,g)
                # Center and Boundary keep identical multiplicities.
                mat=sample(sums,seeds,shared)
                assert np.allclose(mat[0],unit(sums.sum((0,2))))
                values[name]=mat
                winners[name]=minima(mat)
                decision(mat,winners[name],meta,"panel",put)
                detail(sums,index.count[lo:hi],meta,put)
            for summary,keys in A.PANEL_GROUPS.items():
                repeated=all(A.GROUPS[A.PANELS.index(p)]>1 for p in keys)
                joined=average([values[p]for p in keys])
                joint=minima(joined)
                bests={}
                for group in LEADERS:
                    l=[winners[p][group]for p in keys]
                    bests[group]=("|".join(u[0]for u in l),average([u[1]for u in l]))
                    assert np.all(np.nan_to_num(joint[group][1]-bests[group][1])>=-1.e-11)
                meta=dict(clock=clock,panel=summary,replicated=int(repeated))
                decision(joined,bests,meta,"perPanel",put)
                decision(joined,joint,meta,"common",put)
            del values,winners
    for b,clock in enumerate(A.CLOCKS):
        for j,(pi,gap,width)in enumerate(index.strata):
            panel=A.PANELS[pi]
            tally=blocks["slice"][b,:,:,j]
            a=unit(tally.mean(0))
            n=index.tally[j]
            for k in ("practical","same","study","hold","trace","fixed","single"):
                name,key=best(a[None],IDS[k])
                z=a[S.MAIN]
                put("strata",dict(clock=clock,panel=panel,strideOrStart=int(gap),
                   sizeOrBand=int(width//2)if pi==0 else int(width),
                   half=int(width%2)if pi==0 else -1,
                   windows=int(n),pool=k,winner=name,rmse=tally[:,S.MAIN].mean()/n,
                   zero=tally[0,S.HOLD]/n,risk=z,ref=key[0],gain=gain(z,key[0])))
