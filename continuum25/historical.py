"""Reapply the strong earlier library, with a common pilot and no homogeneous route.

These comparators are deliberately costed separately from single-operator
learning. Every rule consumes only the recorded geometry in its reader.
"""
from pathlib import Path
import numpy as np
import json,sys,time,hashlib
from . import handoff as H
from transfer24 import deploy as D,paths as P,refit as T
I=H.I
NAMES=D.J.STRATEGIES
MODES=H.MODES
BATCH=24


def source(root,which,mode,pin=None):
    if which=="smoke":
        with np.load(root/"explore"/"history.npz",allow_pickle=False)as z:
            a=z["v"]
        if I.tag(a)!="6128dd6a5af593ec3c79d97ec1de65c7c99099911f240b6f10bc5a42825e8453":
            raise ValueError("development identity")
        return np.ascontiguousarray(a[[0,11,129,141,355,359,1131,1142]][:,I.arrays()[mode]])
    if which not in ("main","scatter"):
        raise ValueError(which)
    return H.read(root,mode,which=="scatter",pin)


def base(root,which,mode):
    return root/"historical"/which/mode


def tiles(x):
    return [(i,np.ascontiguousarray(x[i:i+BATCH]))for i in range(0,len(x),BATCH)]


def get_tile(folder,i):
    return folder/"inverse"/f"{i:05d}.npz"


def load_tile(file,x,mode):
    with np.load(file,allow_pickle=False)as f:
        if (str(f["digest"])!=I.tag(x)or str(f["mode"])!=mode or
            not np.array_equal(f["idx"],np.flatnonzero(~H.choice(x[:,:16])))):
            raise ValueError("inverse data mismatch")
        r,w=[{k[2:]:f[k]for k in f.files if k.startswith(p+"_")}for p in ("a","b")]
        return f["idx"],r,w,float(f["seconds"])


def invert(storage,root,which,mode,slot=0,stride=1,pin=None):
    x=source(root,which,mode,pin)
    assert np.array_equal(I.sites()[I.arrays()[mode]],D.B.geometry(mode)[0])
    folder=base(root,which,mode)
    prior=P.fit_priors(storage,mode)
    seen=np.flatnonzero(~H.choice(x[:,:16]))
    print("started",mode,slot,len(x),len(seen),flush=True)
    for i,g in tiles(x)[slot::stride]:
        file=get_tile(folder,i)
        if not file.exists():
            t=time.process_time()
            ids=np.flatnonzero(~H.choice(g[:,:16]))
            h=np.ascontiguousarray(g[ids])
            save={}
            if len(h):
                pr=P.H.prior(h,prior)
                r=P.solve(h,mode,pr)
                w=T.process(h,r,mode)
                save.update({"a_"+k:v for k,v in r.items()})
                save.update({"b_"+k:v for k,v in w.items()})
                if not all(np.isfinite(v).all()for v in save.values()):
                    raise ArithmeticError(("inverse nonfinite",i))
            H.dump(file,digest=I.tag(g),mode=mode,idx=ids,seconds=time.process_time()-t,**save)
        ix,r,w,bill=load_tile(file,g,mode)
        print("inverse",mode,i,len(ix),round(bill,2),flush=True)


def check_source(storage,mode,index):
    f=storage/"comparators"/"registry.json"
    if H.checksum(f)!=D.REGISTRY or json.loads(f.read_bytes())[mode][index]!=D.T.line(storage,mode,index):
        raise ValueError("source library changed")


def finish(storage,root,mode,index,choices,pin):
    check_source(storage,mode,index)
    bundle,cost=D.initialize(storage,mode,index)
    wave,heat,networks,fixed,rule=bundle
    for which in choices:
        x=source(root,which,mode,pin)
        folder=base(root,which,mode)
        out=folder/f"round{index}.npz"
        if out.exists():
            verify(out,x,mode,index)
            continue
        t=time.process_time()
        out_rows=[]
        inversions=0.
        keys=[]
        for i,g in tiles(x):
            f=get_tile(folder,i)
            ids,r,w,bill=load_tile(f,g,mode)
            keys.append(H.checksum(f))
            a=np.full((len(g),len(NAMES),16),np.nan)
            inversions+=bill
            if len(ids):
                p,d=D.R.apply_wave(wave,g[ids],r,w)
                vals,_=D.J.read(rule,p,d,0,mode)
                a[ids]=np.stack([vals[k]for k in NAMES],1)
            z=np.flatnonzero(H.choice(g[:,:16]))
            if len(z):
                p=D.S.heater(networks,mode,g[z])
                vals,_=D.J.read(rule,p,D.R.apply_heat(heat,p),1,mode)
                a[z]=np.stack([vals[k]for k in NAMES],1)
            if not np.isfinite(a).all():
                raise ArithmeticError("missing prediction")
            out_rows.append(a)
        H.dump(out,prediction=np.concatenate(out_rows),names=NAMES,mode=mode,
               index=index,input=I.tag(x),inversions=inversions,source=D.REGISTRY,
               setup=cost["totalSetup"],apply=time.process_time()-t,
               inverse=hashlib.sha256("".join(keys).encode()).hexdigest())
        verify(out,x,mode,index)
        print("saved",which,mode,index,H.checksum(out),round(time.process_time()-t,1),flush=True)


def verify(file,x,mode,index):
    with np.load(file,allow_pickle=False)as z:
        a=z["prediction"]
        assert (str(z["input"])==I.tag(x)and str(z["mode"])==mode and int(z["index"])==index
                and tuple(z["names"])==NAMES and a.shape==(len(x),len(NAMES),16)
                and str(z["source"])==D.REGISTRY and np.isfinite(a).all())
        return a


if __name__=="__main__":
    store,root=map(Path,sys.argv[1:3])
    cmd,mode=sys.argv[3:5]
    assert mode in MODES
    if cmd=="finish":
        for i in range(8):
            finish(store,root,mode,i,("main","scatter"),sys.argv[5])
    elif cmd=="smoke":
        invert(store,root,cmd,mode)
        finish(store,root,mode,0,("smoke",),None)
    else:
        invert(store,root,cmd,mode,int(sys.argv[5]),int(sys.argv[6]),*(sys.argv[7:]))
