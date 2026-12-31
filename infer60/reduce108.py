"""Reduce sealed forecasts on GPFS. No training or test-time model selection."""
from pathlib import Path
import time,sys
import numpy as np
from . import seal107 as s
from .registry import save,ar

CLOCKS=s.d.CLOCKS
LOSS=("center","full","constant")
TRAITS=("error","swapped","move","contrast","cosine","agreement")
WATCH=(s.MAIN,"H106_NoTransfer","H106_Raw","H106_NoState","H106_NoScale",
       "H106_NoComponent","H106_NoCondition","H106_NoInitial","H106_Grid",
       "N81_Chart81","Ref_Trace","Ref_TraceShrink","Ref_AKR","Ref_H53","Zero")
INFO=s.last.op.INFO
BINS=(0.,.01,.1,.5,.9,1.)
RED="reduction108a"


def ctr(x):
    return x-x.mean(-1,keepdims=True)


def rms(x):
    return np.sqrt(np.mean(np.square(x),axis=-1))


def lengths(x):
    return np.stack((rms(ctr(x)),rms(x),abs(x.mean(-1))),axis=-2)


def div(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)


def splits(labels):
    """Order of outputs is identical across panels, clocks and training slots."""
    insist=(s.MAIN,s.DUPLICATE)
    broad=[k for k in labels if k not in insist]
    pool=[k for k in broad if not k.startswith("H106_")
          and not (k.startswith("Reuse_") and k.endswith("_Propagate"))]
    external=[k for k in pool if not k.startswith(("Reuse_","Back_"))]
    matched=[k for k in broad if k.startswith("Reuse_") and k.endswith("_Propagate")]
    assert len(broad)==531 and len(pool)==492 and len(matched)==13 and len(external)==433
    assert all(k in pool for k in ("Zero","Ref_Trace","Reuse_Chart81_NoState",
                                   "Reuse_Chart81_NoScale","Reuse_Chart81_Replay"))
    return {k:np.array([labels.index(v)for v in seq],dtype=int)
            for k,seq in (("pool",pool),("broad",broad),("unassisted",external),
                          ("donor",matched))}


def pred(home,doc,row):
    labels=tuple(doc["readers"])
    group,tag,g,n,t,sha=row
    read=lambda *a:s.load(home,doc,row,*a)
    dc=read("linear")["level"][...,s.c.LEVEL,None,None]
    common=read("common")["pred"]+dc
    ext=read("exterior")
    prior=np.concatenate([ext[k][:,20:] for k in ("kernel","edge")],axis=2)+dc
    zero=np.zeros((n,t,1,16))
    for k in s.SLOTS:
        for j,clk in enumerate(CLOCKS):
            old=read("old",k,"fixed" if clk=="early" else clk)["pred"]
            net=read("neural",k,clk)["pred"]
            last=read("last",k,clk)
            est=last["pred"]
            # Centered comparisons are invariant to a common level correction.
            z=np.concatenate((common,old,net,est,prior,zero),axis=2)
            assert z.shape==(n,t,len(labels),16) and z.dtype==np.float64
            np.testing.assert_array_equal(z[:,:,labels.index(s.MAIN)],z[:,:,labels.index(s.DUPLICATE)])
            yield k,j,z,last["diagnostic"]


def verify(home,row):
    group,tag,g,n,t,sha=row
    base=home/s.d.ROOTS[group]
    book=s.d.inventory(home,group)
    p=tag[:-len(str(g))] if group=="public"else tag
    f=base/"metadata"/(p+".json")
    assert ar.stamp(f)==book[p]["record"]
    info=ar.get(f)
    meta=info["meta"][str(g)] if group=="public"else info
    assert meta["instrument"]==sha
    answer=ar.load(base/"answer"/(tag+".npz"),meta["answer"])
    y=answer["z"]
    assert y.dtype==np.float64 and np.isfinite(y).all()
    if group=="public":
        assert y.shape==(n,t,16) and len(info["runs"])==n and info["study"]==p
        if p=="Air":
            raw=ar.load(base/"precision"/(tag+".npz"),meta["precision"])["raw"]
            assert raw.shape==(n,4060+t*107) and raw.dtype==np.float64
            ends=raw[:,-32*t:].reshape(n,t,32)
            narrow=ends.astype("f").astype("d")
            np.testing.assert_array_equal(y,narrow[...,16:]-narrow[...,:16])
            return info,y,ends[...,16:]-ends[...,:16]
        return info,y,None
    idx=answer["restore"]
    assert y.shape==(128,2,16)and idx.shape==(n,)and t==1
    assert info["gap"]==g and tag==f"{info['mode']}_{info['arm']}_{g}"
    assert np.array_equal(np.sort(idx),np.arange(n))
    h,q=s.d.read(home,s.c.LOCK,row,"cpu")
    def equal(a):
        z=a.numpy()[idx].view("u1").reshape(n//2,2,-1)
        return np.all(z[:,0]==z[:,1],axis=-1)
    assert equal(q).all() and np.all(equal(h)==(info["arm"]=="Unseen"))
    return info,y,idx


def clusters(runs):
    return {k:np.unique([r[k]for r in runs],return_inverse=True)[1].reshape(-1)
            for k in ("cluster","alt","run")}


def public(home,doc,row):
    info,y,y64=verify(home,row)
    group,tag,g,n,t,sha=row
    labels=tuple(doc["readers"])
    take=[labels.index(k)for k in WATCH]
    runs=info["runs"]
    ticks=np.array([r["ticks"]for r in runs])
    assert ticks.shape==(n,t)
    arrays=dict(**clusters(runs),ticks=ticks)
    dims=(n,8,len(CLOCKS),len(LOSS),len(labels))
    arrays["watch"]=np.empty((n,t,8,len(CLOCKS),len(take)))
    arrays["qnorm"]=rms(ctr(y))
    arrays["diag"]=np.empty((n,t,len(INFO)))
    for key,Y in (("",y),("64",y64)):
        if Y is None:continue
        arrays["den"+key]=lengths(Y[...,None,:]).sum(1)[...,0]
        arrays["num"+key]=np.empty(dims)
    visits=set()
    for k,j,z,diag in pred(home,doc,row):
        assert (k,j)not in visits
        visits.add((k,j))
        for key,Y in (("",y),("64",y64)):
            if Y is None:continue
            for a in range(0,n,24):
                sl=slice(a,a+24)
                err=lengths(z[sl]-Y[sl,:,None,:])
                arrays["num"+key][sl,k,j]=err.sum(1)
                if key=="":arrays["watch"][sl,:,k,j]=np.take(err[:,:,0],take,axis=2)
        if (k,j)==(0,0):arrays["diag"][:]=diag
        else:
            # Only the state bank drives this segment. The spatial forecast
            # and its displacement vary with the fitted network.
            np.testing.assert_array_equal(arrays["diag"][...,:36],diag[...,:36])
    assert len(visits)==24
    assert np.all((arrays["diag"][...,31]>=0.)&(arrays["diag"][...,31]<=1.))
    for key in ("","64"):
        if "num"+key in arrays:
            np.testing.assert_allclose(arrays["num"+key][:,:,:,:,labels.index("Zero")],
                np.broadcast_to(arrays["den"+key][:,None,None,:],dims[:-1]),rtol=1.e-12,atol=0.)
    return arrays


def pairnum(z,y):
    """One row per independent pair, retaining signed decisions and exact ties."""
    y=ctr(y)
    z=ctr(z)
    true=y[:,0]-y[:,1]
    delta=z[:,0]-z[:,1]
    den=rms(y).sum(1)
    gap=rms(true)
    mass=rms(delta)
    dot=(delta*true[:,None]).mean(-1)
    cosine=np.divide(dot,mass*gap[:,None],out=np.zeros_like(dot),where=(mass*gap[:,None])>0.)
    def err(q):return rms(q-y[:,:,None]).sum(1)
    vals=np.stack((err(z),err(z[:,::-1]),mass,rms(delta-true[:,None]),cosine,dot>0.),axis=1)
    # Every deterministic predictor using the shared current packet must
    # satisfy the bound. With small numerical asymmetry, subtract its norm.
    assert np.all(vals[:,0]+mass>=gap[:,None]-1.e-11*np.maximum(den[:,None],1.e-20))
    norms=np.stack((den,den,den,gap,np.ones_like(den),np.ones_like(den)),axis=1)
    return vals,norms


def pairs(home,doc,row):
    info,y,idx=verify(home,row)
    labels=tuple(doc["readers"])
    n=len(y)
    num=np.empty((n,8,len(CLOCKS),len(TRAITS),len(labels)))
    peak=np.zeros((8,len(CLOCKS),len(labels)))
    visits=set()
    for k,j,z,diag in pred(home,doc,row):
        assert (k,j)not in visits
        visits.add((k,j))
        ordered=z[idx,0].reshape(n,2,len(labels),16)
        num[:,k,j],den=pairnum(ordered,y)
        peak[k,j]=np.abs(ordered[:,0]-ordered[:,1]).max((0,2))
    assert len(visits)==24
    assert np.array_equal(num[...,0,labels.index("Zero")],np.broadcast_to(den[:,None,None,0],num.shape[:3]))
    return dict(num=num,den=den,peak=peak)


def item(root,tag,seal):
    f=root/(tag+".json")
    m=ar.get(f)
    assert m["seal"]==seal and m["tag"]==tag
    return ar.load(f.with_suffix(".npz"),m["sha"])


def run(root,home,digest,i,total):
    doc=s.get(home,digest)
    start=time.time()
    assert root.name==RED and 0<=i<total
    splits(tuple(doc["readers"]))
    for a,row in enumerate(s.d.plans(home)):
        if a%total!=i:continue
        group,tag,g,n,t,sha=row
        f=root/(tag+".npz")
        if f.with_suffix(".json").exists():
            item(root,tag,digest)
            continue
        values=(public if group=="public"else pairs)(home,doc,row)
        stamp=save(f,**values)
        ar.put(f.with_suffix(".json"),dict(tag=tag,group=group,seal=digest,sha=stamp))
        print("done",tag,i,stamp[:12],round(time.time()-start,2),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    root,home,key,i,n=sys.argv[1:]
    run(Path(root),Path(home),key,int(i),int(n))
