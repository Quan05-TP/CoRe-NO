"""Build mixed-layout source folds, then strictly separated policy-specific queries."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from observatory import inputs as io
from observatory.inputs import FOLDS,TASKS,fold,save,sha,controls,physical,cone,bank
from . import policy,moments

ARMS = ("Active","Geometry","Fixed","Random","H11")
CPU = ("SpectralProbe","SpectralPrior","SpectralFlat","Cone","ConeLocal","ConeGlobal",
       "Trace","Hold",*controls.ARMS,*moments.NAMES[4:])


def fit_policy(root,t):
    x,y=io.source(root,t,"train")
    p=policy.fit(x,y,np.repeat([0,1],192))
    for xy in p.layouts:
        io.mask(xy)
        if not set(map(tuple,p.first)).issubset(map(tuple,xy)):
            raise ValueError("pilot not nested")
    return p


def read(z):
    with np.load(z,allow_pickle=False) as a:
        return {k:a[k] for k in a.files}


def normalize(z):
    z=z.astype("f8")
    mu=z[:,-1:].mean(-1,keepdims=True)
    sd=np.sqrt(np.mean((z-mu)**2,(1,2),keepdims=True)).clip(1.e-8)
    return ((z-mu)/sd).astype("f4"),mu,sd


def grid(z,xy):
    g=np.zeros((len(z),5,20,20),np.float32)
    g[:,:,io.mask(xy)]=z
    return g


def selected(x,p,arm):
    z,k=p.acquire(x,arm)
    if k.shape!=(len(x),) or k.dtype.kind not in "iu" or k.min()<0 or k.max()>=len(p.layouts):
        raise ValueError("indices")
    if z.shape!=(len(x),5,15) or not np.isfinite(z).all():
        raise ValueError("nonfinite values")
    return z,k


def source(root,t):
    start=time.monotonic()
    cache=root/"cache"
    p=fit_policy(root,t)
    train,y=io.source(root,t,"train")
    valid,w=io.source(root,t,"val")
    x=np.concatenate([train,valid])
    ans=np.concatenate([y,w])
    batch=[]
    for xy in p.layouts:
        z,mu,sd=normalize(x[:,:,xy[:,0],xy[:,1]])
        with io.layout(xy):
            a=grid(z,xy)
            refs=physical.predict(a)
            refs.update(cone.predict(a))
            refs["Trace"]=bank.predict(a)[0]
            initial=refs["SpectralProbe"].astype("f4")
            refs["SpectralProbe"]=initial
            feat=moments.compute(z,xy,refs)
        batch.append(dict(z=z,feat=feat,y=((ans-mu)/sd).astype("f4"),prior=initial,sd=sd,mu=mu))
    tensors={k:np.stack([b[k] for b in batch]) for k in batch[0]}
    if not all(np.isfinite(v).all() for v in tensors.values()):
        raise ValueError("training inputs")
    choices={arm:selected(x,p,arm)[1] for arm in ARMS}
    save(cache/(t+".npz"),layouts=np.asarray(p.layouts),first=p.first,**tensors,**choices)
    print("source",t,len(batch),round(time.monotonic()-start,2),flush=True)


def analytic(z,xy,cache,j):
    # Every analytic method for this query has exactly the selected sites.
    q=grid(z,xy)
    result={}
    with io.layout(xy):
        result.update(physical.predict(q))
        result.update(cone.predict(q))
        tr,_,info=bank.predict(q)
        result["Trace"]=tr
        result["Hold"]=np.repeat(tr.mean(1,keepdims=True),2,axis=1)
    x=cache["z"][j].astype("f8")
    y=cache["y"][j].astype("f8")
    ids=controls._sites(io.mask(xy))
    for arm in controls.ARMS:
        best=float("inf")
        for _,fn,_ in controls._candidates(arm,x[:384],y[:384],ids):
            loss=io.criterion(fn(x[384:432]),y[384:432])
            if loss<best:
                best,winner=loss,fn
        if not np.isfinite(best):
            raise ValueError(arm)
        result[arm]=winner(z.astype("f8"))
    result["SpectralProbe"]=result["SpectralProbe"].astype("f4")
    feat=moments.compute(z,xy,result)
    for j,name in enumerate(moments.NAMES[4:],4):
        result[name]=moments.decode(result["SpectralProbe"],feat[:,:,j])
    return result,feat


def query(root,t):
    start=time.monotonic()
    f=fold(t)
    c=read(root/"cache"/(f+".npz"))
    p=fit_policy(root,f)
    if not np.array_equal(p.layouts,c["layouts"]) or not np.array_equal(p.first,c["first"]):
        raise ValueError("layout hash")
    x=io.query(root,t)
    batches=[]
    for arm in ARMS:
        raw,k=selected(x,p,arm)
        z,mu,sd=normalize(raw)
        batches.append(dict(z=z,mu=mu,sd=sd,layout=k))
    q={k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    result={k:np.full((len(q["z"]),2,100),np.nan) for k in CPU}
    q["feat"]=np.full((len(q["z"]),16,16),np.nan,dtype="f4")
    for j,xy in enumerate(p.layouts):
        ids=np.flatnonzero(q["layout"]==j)
        if not len(ids):
            continue
        refs,feat=analytic(q["z"][ids],xy,c,j)
        q["feat"][ids]=feat
        for k,v in refs.items():
            result[k][ids]=v
    # Use one FP32 prior for all models and the independent control to avoid tie artifacts.
    result["SpectralProbe"]=result["SpectralProbe"].astype("f4")
    if any(not np.isfinite(a).all() for a in result.values()):
        raise ValueError("missing control")
    if not np.isfinite(q['feat']).all(): raise ValueError('missing features')
    save(root/"query"/(t+".npz"),**q,**result)
    print("query",t,len(x),round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    root,kind,t=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
    if (root/"labels").exists():
        raise ValueError("labels forbidden here")
    if kind=="source" and t in FOLDS:
        source(root,t)
    elif kind=="query" and t in TASKS:
        query(root,t)
    else:
        raise ValueError(kind)
