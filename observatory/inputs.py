"""Convert each layout to 75 values. Precompute an identical analytic prior for all arms."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import hashlib
import json
import sys
import time
import numpy as np
from evolve import panel,controls
from latent import bank
from subspace import physical
from pathway import cone
from . import design

FOLDS = design.DOMAINS
TASKS = FOLDS+("Maze",)
LAYOUTS = design.KEYS
def fold(t):
    return "Acoustic" if t=="Maze" else t


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, **data):
    p.parent.mkdir(parents=True, exist_ok=True)
    q=p.with_suffix(".partial")
    with q.open("wb") as f:
        np.savez(f,**data)
    q.replace(p)


def mask(xy):
    xy=design._check(np.asarray(xy))
    m=np.zeros((20,20),bool)
    m[tuple(xy.T)]=True
    if not np.array_equal(np.argwhere(m),xy):
        raise ValueError("layout order")
    return m


@contextmanager
def layout(xy):
    # These legacy single-layout caches are process-local. No multithreading.
    physical._folds.cache_clear()
    cone._geometry.cache_clear()
    try:
        with patch.object(panel,"MASK",mask(xy)), patch.object(physical,"SITES",tuple(xy.ravel())):
            yield
    finally:
        physical._folds.cache_clear()
        cone._geometry.cache_clear()


def normalize(x,xy):
    z=design.read(x,xy).astype("f8")
    mu=z[:,-1:].mean(2,keepdims=True)
    sd=np.sqrt(np.mean((z-mu)**2,(1,2),keepdims=True)).clip(1.e-8)
    q=np.zeros((len(x),5,20,20),np.float32)
    q[:,:,mask(xy)]=(z-mu)/sd
    return q,mu,sd


def pack(q,xy,prior):
    # Fixed clockfit interface. Only these first 275 positions are unpacked.
    values=q[:,:,mask(xy)].reshape(len(q),75)
    x=np.zeros_like(q)
    x.reshape(len(x),-1)[:,:275]=np.column_stack([values,prior.reshape(len(x),200)])
    return x


def source(root,t,split):
    p=root/"source"
    tasks=[k for k in FOLDS if k!=t]
    info=json.loads((p/"manifest.json").read_bytes())
    x,y,domains,groups=design._load(p,info,tasks,split)
    if split=="val":
        # Split the 48 validation examples per family into 24 for selection and
        # 24 for calibration. Reorder by a deterministic hash of group ID.
        order=[]
        for k in tasks:
            names=info[k+".val.npz"]["group"]
            order.append(np.array(sorted(range(48),key=lambda i:hashlib.sha256(names[i].encode()).digest())))
        ids=np.r_[order[0][:24],48+order[1][:24],order[0][24:],48+order[1][24:]]
        x,y=x[ids],y[ids]
    return x,y


def query(root,t):
    p=root/"queries"/(t+".test.npz")
    meta=json.loads((p.parent/"manifest.json").read_bytes())[p.name]
    if sha(p)!=meta["sha256"]:
        raise ValueError(t)
    with np.load(p,allow_pickle=False) as q:
        if set(q.files)!={"x","group"} or q["group"].tolist()!=meta["group"]:
            raise ValueError("query contents")
        return q["x"]


def prepare(root,t,where):
    p=root/"layouts"/(t+".json")
    if sha(p)!=json.loads((root/"design_val.json").read_bytes())[t]["layout_sha256"]:
        raise ValueError("changed layout")
    xy=np.array(json.loads(p.read_bytes())[where])
    if where=="H9" and not np.array_equal(mask(xy),panel.MASK):
        raise ValueError("old layout")
    train,ty=source(root,t,"train")
    val,vy=source(root,t,"val")
    x,mu,sd=normalize(train,xy)
    y=((ty-mu)/sd).astype("f4")
    v,m,s=normalize(val,xy)
    w=((vy-m)/s).astype("f4")
    # Prior is fixed, sample-local, labels excluded. Test queries are handled separately.
    with layout(xy):
        pri=physical.predict(np.concatenate((x,v)))["SpectralProbe"]
    a,b=pack(x,xy,pri[:len(x)]), pack(v,xy,pri[len(x):])
    if not all(np.isfinite(u).all() for u in (a,b,y,w)):
        raise ValueError("nonfinite")
    save(root/"cache"/f"{t}.{where}.npz",xy=xy,x=a,y=y,v=b[:48],w=w[:48],
         cal=b[48:],cal_y=w[48:],cal_sd=s[48:],cal_mu=m[48:])


def forecasts(root,t,where):
    f=fold(t)
    xy=np.array(json.loads((root/"layouts"/(f+".json")).read_bytes())[where])
    x,y=source(root,f,"train")
    v,w=source(root,f,"val")
    x,m,s=normalize(x,xy)
    y=(y-m)/s
    v,m,s=normalize(v[:48],xy)
    w=(w[:48]-m)/s
    q,mu,sd=normalize(query(root,t),xy)
    start=time.monotonic()
    # Use the same relative validation loss as the neural models, including
    # the central signed difference, to choose each model's hyperparameters.
    ids=controls._sites(mask(xy))
    train,valid,test=[controls._pack(z,ids) for z in (x,v,q)]
    rows,meta={},{}
    for key in controls.ARMS:
        bt=time.monotonic()
        best=float("inf")
        for cfg,fn,_ in controls._candidates(key,train,y,ids):
            pred=fn(valid)
            val=float(criterion(pred,w))
            if val<best:
                best,choice,model=val,cfg,fn
        if not np.isfinite(best):
            raise FloatingPointError(key)
        rows[key]=model(test)
        meta[key]=dict(config=choice,val=best,wall=time.monotonic()-bt)
    with layout(xy):
        rows.update(physical.predict(q))
        rows.update(cone.predict(q))
        rows["Trace"],_,diag=bank.predict(q)
        rows["Hold"]=np.repeat(rows["Trace"].mean(1,keepdims=True),2,axis=1)
        # Source-only calibration for the analytic uncertainty comparator.
        cx,cy=source(root,f,"val")
        cx,cm,cs=normalize(cx[48:],xy)
        cp,_,cd=bank.predict(cx)
        target=(cy[48:]-cm)/cs
        trace_cal=np.abs(np.diff(cp-target,axis=1)[:,0])
        trace_cal=trace_cal/np.sqrt(cd["change_variance"]+1.e-8)
        trace_width=np.sqrt(diag["change_variance"]+1.e-8)*sd[:,0]
        save(root/"trace"/f"{t}.{where}.npz",ratios=trace_cal,scale=trace_width)
    if any(value.shape!=(64,2,100) or not np.isfinite(value).all() for value in rows.values()):
        raise ValueError("control forecasts")
    save(root/"test"/f"{t}.{where}.npz",x=pack(q,xy,rows["SpectralProbe"]),mu=mu,sd=sd,xy=xy)
    save(root/"analytic"/f"{t}.{where}.npz",**{k:p*sd+mu for k,p in rows.items()})
    meta["all_seconds"]=time.monotonic()-start
    (root/"analytic"/f"{t}.{where}.json").write_text(json.dumps(meta,default=float))


def criterion(pred,y):
    def center(z):
        return z.reshape(len(z),-1,10,10)[:,:,3:7,3:7]
    def rms(z):
        return np.sqrt(np.mean(z.reshape(len(z),-1)**2,1)+1e-6)
    def relative(z,t):
        return rms(z)/np.sqrt(rms(t)**2+.01)
    e=pred-y
    d=e[:,1]-e[:,0]
    t=y[:,1]-y[:,0]
    return np.mean(.4*relative(center(d),center(t))+.2*relative(d,t)+
                   .2*relative(center(e),center(y))+.2*relative(e,y))


if __name__=="__main__":
    root=Path(sys.argv[1])
    for t in sys.argv[2:] or TASKS:
        for where in LAYOUTS:
            if t!="Maze":
                prepare(root,t,where)
            forecasts(root,t,where)
            print(t,where,flush=True)
