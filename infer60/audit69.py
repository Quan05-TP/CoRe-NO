"""CPU reconciliation using orthogonal contrasts and indicator contractions.

Read the sealed prediction files without the GPU reduction loader, rebuild
target groups from the registered counts, invert the power of two conditioning
from paid values, and reproduce every score contribution for every unit.
"""
from pathlib import Path
import sys
import numpy as np
from .ledger69 import (COUNTS,MODEL,STRATEGY,NAMES,SLOTS,PANELS,INDEPENDENT,ar,TICKS,GAPS,
            split,sealed,tag,N,ORD,FORE,TRAINED,PRIMARY,LINEAR,RUNS,RED,table,HISTORY,plans)
from .support69 import READOUT,EXPOSURES
from .adapt68 import METHODS
from . import book69 as b

TOL=2.e-9


def norm2(x):
    # Orthonormal Helmert contrasts by cumulative sums rather than centering.
    # Independent of the torch implementation and the other contrast routines.
    j=np.arange(1,16)
    contrast=(np.cumsum(x[...,:-1],-1)-j*x[...,1:])/np.sqrt(j*(1+j))
    return np.stack((np.linalg.norm(contrast,axis=-1),np.linalg.norm(x,axis=-1)),axis=-1)*.25


def direct(predict,y,a,starts,steps,models=b.READERS,strategies=b.ACTIONS):
    """predict(a) returns all predictions for one realization of the purchase."""
    n=len(y)
    K=len(starts)
    left=np.append(starts,n)
    grid=np.zeros((K,len(models),len(strategies),2))
    fixed=np.zeros((K,N,2))
    rate=np.zeros((K,N))
    core=[]
    for k in range(N):
        fields=predict(k)
        assert fields.shape==(n,len(models),16)
        r=norm2(fields-y[:,None])
        core.append(r[:,0])
        code=(a==k).astype("d")
        # One dense matrix product in each simulation unit.
        for u,(i,j)in enumerate(zip(left,left[1:])):
            z=code[i:j].T@r[i:j].reshape(j-i,-1)
            grid[u]+=z.reshape(len(strategies),len(models),2).swapaxes(0,1)
            rate[u,k]=code[i:j,0].sum()
            fixed[u,k]=r[i:j,0].sum(0)
    # Separate path for single-reader decisions, including random policies.
    core=np.stack(core,1)
    choices=core[np.arange(n)[:,None],a]
    rng=np.bincount(a[:,0].astype('i8'),minlength=N)/n
    local=np.empty_like(core[:,0])
    for j in range(0,n,steps):
        s=slice(j,j+steps)
        prop=np.bincount(a[s,0].astype("i8"),minlength=N)/steps
        local[s]=np.einsum("bki,k->bi",core[s],prop)
    other=np.stack((core.sum(1)/N,np.einsum("bki,k->bi",core,rng),local,np.min(core,1)),1)
    actual=np.concatenate((choices,other),1)
    return dict(grid=grid,target=np.add.reduceat(norm2(y),starts,axis=0),fixed=fixed,
            frequency=rate,decision=np.add.reduceat(actual,starts,axis=0))


def compare(our,ref):
    assert set(our)==set(ref)
    den=ref["target"].sum(0)
    den=np.where(den>0.,den,1.)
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


def inputs(home,reg,doc,code):
    v=ar.load(home/"pilot69a"/(code+".npz"),reg[code]["pilot"])["v"]
    w=ar.load(home/"extra69a"/(code+".npz"),reg[code]["extra"])["v"]
    mx=np.maximum(abs(v).max(1)[:,None],abs(w).max(2))
    s=2.**np.frexp(mx.astype(float))[1]
    assert ar.sha(s.tobytes())==doc["units"][code]
    z={}
    for k in range(N):
        blob=ar.load(home/FORE/"control"/code/(str(k)+".npz"),doc["entries"][f"ref/{code}/{k}"])
        for m in LINEAR:z.setdefault(m,[]).append(blob[m])
    return {m:np.stack(z[m],1)for m in LINEAR},s


def run(home,dest,slot,key):
    pred,doc,receipt,lock=b.sealed(home,key)
    reg=split(home)
    r=home/RED/str(slot)
    proof=ar.get(r/"proof.json")
    assert proof["seal"]==key and proof["slot"]==slot
    rows=[]
    for p,g in plans():
        code=tag(g,p)
        y=ar.load(home/"answer69a"/(code+".npz"),reg[code]["answer"])["v"]
        starts=np.arange(RUNS[p])*int(reg[code]["centers"]*reg[code]["steps"])
        assert starts[-1]+starts[1]==len(y)==COUNTS[p]
        linear,s=inputs(home,reg,doc,code)
        for t in TICKS:
            name=t+code
            f=home/ORD/str(slot)/(name+".npz")
            order=ar.load(f,lock["orders"][str(slot)]["files"][name])
            fields=dict(linear)
            for m in TRAINED:
                sh=doc["entries"][f"{slot}/{t}/{m}/{code}"]
                z=ar.load(home/FORE/t/str(slot)/m/(code+".npz"),sh)
                fields[m]=z.pop("pred")
                if m==PRIMARY:z.pop("audit")
                assert not set(z)&set(fields)
                fields.update(z)
            assert set(fields)==set(MODEL)
            def packet(a):
                return np.stack([fields[m][:,a]for m in MODEL],axis=1)*s[:,a,None,None]
            def check(predict,a):
                result=direct(predict,y,a,starts,reg[code]["steps"])
                base=ar.load(r/(name+".npz"),proof["files"][name])
                q=compare(result,base)
                rows.append(dict(slot=slot,clock=t,track="Joint",panel=p,gap=g,units=len(starts),**q))
                print("complete",slot,g,p,t,q["max_score"],flush=True)
            path=home/FORE/"historical"/t/str(slot)/(code+".npz")
            aux=ar.load(path,doc["history"][f"{slot}/{t}/{code}"])["raw"]
            new=ar.load(home/b.FORECAST/str(slot)/(name+".npz"),
                        pred["fields"][f"{slot}/{t}/{code}"])["field"]
            current=ar.load(home/b.PURCHASE/str(slot)/(name+".npz"),
                     receipt["slots"][str(slot)]["files"][name])["choice"]
            def extended(a):
                baseline=packet(a)
                np.testing.assert_allclose(aux[:,a,METHODS.index("NoHistory")],
                    baseline[:,MODEL.index(PRIMARY)],rtol=1.e-10,atol=1.e-10)
                return np.concatenate((new[:,a],aux[:,a],baseline),axis=1)
            acts=np.column_stack((current,order["exterior"],order["picks"]))
            check(extended,acts)
            del aux,fields,new
    assert len(rows)==16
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
