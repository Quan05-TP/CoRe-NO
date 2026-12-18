"""Unlabeled packets and training labels. Keep the fine test solve in score()."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from . import fields, refine, defect

SEED = 310913
N = dict(train=512, val=128, test=256)
PUBLIC = "SC"
OLD = ("HX","LDC","EL","PO","CY","AR")


def save(path, data):
    validate_context(data)
    assert np.isfinite(data["f"]).all() and data["f"].shape[-1]==6
    assert len(np.unique(data["group"]))==len(data["q"])
    assert np.allclose(data["w"].sum(axis=1),1,atol=.001)
    assert "y" not in data or data["f"].shape[:-1]==data["y"].shape
    with path.open('xb') as f:
        np.savez(f,**data)


def read(root,task,split):
    with np.load(Path(root)/f"{task}.{split}.npz",allow_pickle=False) as z:
        if split=="test" and "y" in z.files:
            raise ValueError("label in forecast packet")
        data=dict(z)
        validate_context(data)
        return data


def validate_context(data):
    if "context" in data:
        c=data["context"]
        if c.shape!=(*data["f"].shape[:-1],8) or c.dtype.kind!="f" or not np.isfinite(c).all():
            raise ValueError("invalid external context")


def panel(root,task,split):
    return hashlib.sha256((Path(root)/f"{task}.{split}.npz").read_bytes()).hexdigest()


def _sc_context(mod,b):
    from .context import extend
    with np.load(mod._location("UNIFIED_SC_ROOT")/"drivers.npz",allow_pickle=False) as z:
        full_q=z["q"]
    result=[]
    for start in range(0,len(b["x"]),32):
        x=b["x"][start:start+32]
        full=mod._features(x,np.broadcast_to(full_q,(len(x),*full_q.shape)))
        for i,full_f in enumerate(full,start):
            result.append(extend(full_f,full_q,b["q"][i],b["f"][i]))
    return np.asarray(result,"f4")[:,:,None,:]


def _flux_context(b,idx):
    from .context import extend
    full_q=fields._stencil(defect.M)[0][1:-1,1:-1].reshape(-1,2).astype("f4")
    values,extra=[],[]
    for x,q,j in zip(b["x"],b["q"],idx):
        if not np.array_equal(full_q[j],q):
            raise ValueError("unexpected flux query order")
        full_f=defect._run(x).reshape(-1,6)[:,[2,1,0,3,4,5]].astype("f4")
        f=full_f[j]
        values.append(f)
        extra.append(extend(full_f,full_q,q,f))
    return np.stack(values)[:,:,None,:],np.asarray(extra,"f4")[:,:,None,:]


def prepare(root,task,split,flux=False,context=False):
    t = time.perf_counter()
    if task==fields.UNSEEN and split!="test":
        raise ValueError("Combined is forecast only")
    if context and (not flux or task in OLD):
        raise ValueError("context requires flux and a new task")
    if task in OLD:
        from .legacy import prepare as old
        for role,data in zip(("train","val"),old(task,"data","cuda")):
            save(root/f"{task}.{role}.npz",data)
        print(task,"legacy",time.perf_counter()-t,flush=True)
        return
    if task==PUBLIC:
        from . import public_new as mod
        n = 1000 if split=="test" else N[split]
        fn = mod.inputs if split=="test" else mod.generate
        data = fn(task,split,SEED,n)
        extra = _sc_context(mod,data) if context else None
        data = {k:data[k] for k in ("q","f","w","group","y") if k in data}
        if context:
            data["context"]=extra
        if data["f"].ndim==3:
            data["f"] = data["f"][:,:,None,:]
    else:
        b,idx=fields._observations(task,split,SEED,N[split])
        data={k:b[k] for k in ("q","w","group")}
        before=time.perf_counter()
        if context:
            data["f"],data["context"]=_flux_context(b,idx)
        else:
            fn=defect.approximations if flux else refine.approximations
            a=np.stack([fn(x,q) for x,q in zip(b["x"],b["q"])])
            data["f"]=(a[:,:,[2,1,0,3,4,5]] if flux else a)[:,:,None,:]
        data["prior_seconds"]=np.array(time.perf_counter()-before)
        if split!="test":
            data["y"]=np.stack([fields._solve(x,fields.GRID)[1:-1,1:-1,0].reshape(-1,1)[j]
                                for x,j in zip(b["x"],idx)]).astype("f4")
    if split=="test" and "y" in data:
        raise ValueError("test requires inputs only")
    save(root/f"{task}.{split}.npz",data)
    print(task,split,data["f"].shape,time.perf_counter()-t,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("tasks",nargs="+",choices=(*OLD,*fields.ALL,PUBLIC))
    p.add_argument("--splits",nargs="+",default=["train","val","test"])
    p.add_argument("--flux",action="store_true")
    p.add_argument("--context",action="store_true")
    a=p.parse_args()
    if a.context and (not a.flux or any(t in OLD for t in a.tasks)):
        p.error("--context requires --flux and new tasks only")
    a.root.mkdir(exist_ok=True,parents=True)
    for task in a.tasks:
        for split in (["legacy"] if task in OLD else a.splits):
            prepare(a.root,task,split,a.flux,a.context)
