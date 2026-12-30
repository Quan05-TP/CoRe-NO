"""CPU reconciliation using orthogonal contrasts and indicator contractions.

Read the sealed prediction files without the GPU reduction loader, rebuild
target groups from the registered counts, invert the power of two conditioning
from paid values, and reproduce every score contribution for every unit.
"""
from pathlib import Path
import sys
import numpy as np
from .ledger65 import (COUNTS,MODEL,STRATEGY,NAMES,SLOTS,PANELS,INDEPENDENT,ar,TICKS,GAPS,
            split,sealed,tag,N,ORD,FORE,TRAINED,PRIMARY,LINEAR,UNITS,RED,table)

TOL=2.e-9


def norm2(x):
    # Orthonormal Helmert contrasts by cumulative sums rather than centering.
    # Independent of the torch implementation and the other contrast routines.
    j=np.arange(1,16)
    contrast=(np.cumsum(x[...,:-1],-1)-j*x[...,1:])/np.sqrt(j*(1+j))
    return np.stack((np.linalg.norm(contrast,axis=-1),np.linalg.norm(x,axis=-1)),axis=-1)*.25


def direct(predict,y,a,starts):
    """predict(a) returns all predictions for one realization of the purchase."""
    n=len(y)
    K=len(starts)
    left=np.append(starts,n)
    grid=np.zeros((K,len(MODEL),len(STRATEGY),2))
    fixed=np.zeros((K,N,2))
    rate=np.zeros((K,N))
    core=[]
    for k in range(N):
        fields=predict(k)
        assert fields.shape==(n,len(MODEL),16)
        r=norm2(fields-y[:,None])
        core.append(r[:,0])
        code=(a==k).astype("d")
        # One dense matrix product in each simulation unit.
        for u,(i,j)in enumerate(zip(left,left[1:])):
            z=code[i:j].T@r[i:j].reshape(j-i,-1)
            grid[u]+=z.reshape(len(STRATEGY),len(MODEL),2).swapaxes(0,1)
            rate[u,k]=code[i:j,0].sum()
            fixed[u,k]=r[i:j,0].sum(0)
    # Separate path for single-reader decisions, including random policies.
    core=np.stack(core,1)
    choices=core[np.arange(n)[:,None],a]
    rng=np.bincount(a[:,0].astype('i8'),minlength=N)/n
    other=np.stack((core.sum(1)/N,np.einsum("bki,k->bi",core,rng),np.min(core,1)),1)
    actual=np.concatenate((choices,other),1)
    return dict(grid=grid,target=np.add.reduceat(norm2(y),starts,axis=0),fixed=fixed,
            frequency=rate,decision=np.add.reduceat(actual,starts,axis=0))


def compare(our,ref):
    assert set(our)==set(ref)
    den=ref["target"].sum(0)
    n=0
    rel=0.
    whole=0.
    for name,value in ref.items():
        a=our[name]
        assert value.shape==a.shape and np.isfinite(value).all() and np.isfinite(a).all()
        if name=="frequency":
            np.testing.assert_array_equal(value,a)
            continue
        err=(value-a)/den
        rel=max(rel,float(np.abs(err).max()))
        if name in ("grid","decision"):
            n+=int(err[0].size//2)
            whole=max(whole,float(np.abs(err.sum(0)).max()))
    if not max(whole,rel)<TOL:raise ArithmeticError((rel,whole))
    return dict(points=n,max_unit=rel,max_score=whole)


def inputs(home,reg,doc,p,j):
    id_=tag(GAPS[j],p)
    v=ar.load(home/"pilot65a"/(p+".npz"),reg[p]["pilot"])["v"][:,j]
    w=ar.load(home/"extra65a"/(p+".npz"),reg[p]["extra"])["v"][:,j]
    mx=np.maximum(abs(v).max(1)[:,None],abs(w).max(2))
    s=2.**np.frexp(mx.astype(float))[1]
    assert ar.sha(s.tobytes())==doc["units"][id_]
    z={}
    for k in range(N):
        blob=ar.load(home/FORE/"control"/id_/(str(k)+".npz"),doc["entries"][f"ref/{id_}/{k}"])
        for m in LINEAR:z.setdefault(m,[]).append(blob[m])
    return {m:np.stack(z[m],1)for m in LINEAR},s


def run(home,dest,slot,key):
    doc,lock=sealed(home,key)
    reg=split(home)
    r=home/RED/str(slot)
    proof=ar.get(r/"proof.json")
    assert proof["seal"]==key and proof["slot"]==slot
    rows=[]
    for p in PANELS:
        j=reg[p]
        y=ar.load(home/"answer65a"/(p+".npz"),j["answer"])["y"].astype("d")
        counts=np.asarray(j["members"])
        starts=counts[counts>0].cumsum()-counts[counts>0]
        assert len(starts)==UNITS[p] and len(y)==COUNTS[p]
        for ix,g in enumerate(GAPS):
            code=tag(g,p)
            linear,s=inputs(home,reg,doc,p,ix)
            for t in TICKS:
                name=t+code
                f=home/ORD/str(slot)/(name+".npz")
                choice=ar.load(f,lock["orders"][str(slot)]["files"][name])["picks"]
                fields=dict(linear)
                for m in TRAINED:
                    sh=doc["entries"][f"{slot}/{t}/{m}/{code}"]
                    z=ar.load(home/FORE/t/str(slot)/m/(code+".npz"),sh)
                    fields[m]=z.pop("pred")
                    if m==PRIMARY:z.pop("audit")
                    assert not set(z)&set(fields)
                    fields.update(z)
                assert set(fields)==set(MODEL)
                def prediction(a):
                    return np.stack([fields[m][:,a]for m in MODEL],axis=1)*s[:,a,None,None]
                actual=direct(prediction,y,choice,starts)
                ref=ar.load(r/(name+".npz"),proof["files"][name])
                check=compare(actual,ref)
                rows.append(dict(slot=slot,clock=t,panel=p,gap=g,units=len(starts),**check))
                print("complete",slot,g,p,t,check["max_score"],flush=True)
    f=dest/(str(slot)+".csv")
    table(f,rows)
    ar.put(f.with_suffix(".json"),dict(slot=slot,seal=key,sha=ar.stamp(f),
          proof=ar.stamp(r/"proof.json"),points=sum(q["points"]for q in rows),
          maximum=max(max(q["max_unit"],q["max_score"])for q in rows)))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,root,key=sys.argv[1:]
    assert job==INDEPENDENT
    run(Path(root),Path(job),int(i),key)
