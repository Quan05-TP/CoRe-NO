"""Development windows with alternative surrounding station layouts.

Use already-scored trajectories, never unreleased scores. Retain only
the purchased-site catalogue and targets for development.
"""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .rim_plan import GAPS, CORE, sites, slots, K, STRIDES, frames_at, rings
from .dev import subset
from .archive import stamp, sha, pack, get, put, load
from .cut_data import run_layer, heat_windows
from observatory.h15.ranges import request

PANELS=("Interface","Inclusion","Rolls","Buoyant")
SITES=sites()


def cases(u,t,centers,scale,r=1,periodic=False):
    points=np.asarray(SITES+list(CORE))
    assert len(u)==len(t)==5 and np.all(np.diff(t)>0)
    xy=np.asarray(centers)[:,None,:]+r*points
    h,w=u.shape[1:]
    if periodic:xy[...,0]%=h
    assert xy.min()>=0 and (xy<np.array([h,w])).all()
    v=u[:,xy[...,0],xy[...,1]].transpose(1,0,2)
    return dict(x=v[:,:,:-16].astype('f'),y=(v[:,-1,-16:]-v[:,-2,-16:]).astype('f'),
                scale=np.full(len(v),scale,np.int16),dt=np.full(len(v),np.diff(t).mean(),np.float32))


def join(parts):
    a=list(parts)
    assert a and all(set(b)==set(a[0])for b in a)
    return {k:np.concatenate([v[k]for v in a])for k in sorted(a[0])}


def compressed(x):
    n=len(x)
    assert n==7 and x.shape[1]==x.shape[2]
    h=x.shape[1]
    step=2./101 if h==256 else 84./55.
    for r in ((1,3,6)if h==256 else (1,3)):
        grid=(h//2,)if r*18>h//4 else (h//4,h*3//4)
        for t in (0,1,2):
            yield cases(x[t:t+5],np.arange(5)*step,[(i,j)for i in grid for j in grid],r,r)


def emit(root,name,v,meta):
    f=root/(name+".npz")
    root.mkdir(exist_ok=True,parents=True)
    if f.exists():
        assert all(np.array_equal(v[k],a)for k,a in load(f).items())
        h=stamp(f)
    else:h=pack(f,**v)
    put(f.with_suffix(".json"),dict(rows=len(v["x"]),data=h,inputs=meta))


def check(root,name):
    f=root/(name+".json")
    if not f.is_file():return False
    assert get(f)["data"]==stamp(f.with_suffix(".npz"))
    return True


def fetch(root,pool,name,path):
    meta=get(path)
    topic=name+path.stem
    if check(root,topic):
        assert get(root/(topic+".json"))["inputs"]==meta["frames"]
        return
    h=128 if name=="Buoyant"else 256
    dtype="<f8"if h==128 else "<f4"
    start=27 if h==128 else 46
    frame=h*h*np.dtype(dtype).itemsize
    off=meta["base"]+start*frame
    def getpart(begin,count):
        try:return request(meta["url"],off+begin*frame,count*frame,tries=4)[0]
        except OSError:
            if count<=1:raise
            a=count//2
            return getpart(begin,a)+getpart(begin+a,count-a)
    # Keep raw public data only in memory.
    raw=getpart(0,7)
    assert sha(raw)==meta["frames"]
    x=np.frombuffer(raw,dtype).reshape(7,h,h).astype("f")
    emit(root,topic,join(compressed(x)),meta["frames"])


def download(root,pool):
    tasks=list(subset(pool))
    with ThreadPoolExecutor(5)as workers:
        items=[workers.submit(fetch,root,pool,k,p)for k,p in tasks]
        for i,f in enumerate(items):
            f.result()
            if i%10==9:print("receipt",i+1,flush=True)
    for k in set(q for q,p in tasks):
        names=[k+p.stem for q,p in tasks if q==k]
        merge(root,k,names)


def merge(root,panel,names):
    parts=[]
    meta={}
    for i,key in enumerate(names):
        f=root/(key+".npz")
        p=get(f.with_suffix(".json"))
        assert p["data"]==stamp(f)and key not in meta
        v=load(f)
        v["idx"]=np.full(len(v["x"]),i,np.int32)
        parts.append(v)
        meta[key]=p["inputs"]
    emit(root.parent/"panels",panel,join(parts),meta)


def layer(root,device):
    # First 12 already unblinded CUT trajectories. Check the same
    # 4x4 patch changes to ensure matching centers across reconstructions.
    for i in range(0,12,4):
        if all(check(root,f"Rolls{j}") for j in range(i,i+4)):continue
        for u,m in run_layer(96,range(i,i+4),device):
            j=m["case"]
            v=join(cases(x[-5:],np.arange(5)*dt,centers,h,1,True)
                   for x,dt,h,centers in heat_windows(u))
            path=root.parent.parent/"cut"/"cache"/f"Rolls{j}.npz"
            if path.exists():
                previous=load(path)
                np.testing.assert_allclose(v["y"],previous["y"],atol=1.e-6,rtol=1.e-4)
                np.testing.assert_array_equal(v["scale"],previous["scale"])
            emit(root,f"Rolls{j}",v,m["digest"])
        print("simulated",i+4,flush=True)
    merge(root,"Rolls",[f"Rolls{j}"for j in range(12)])


if __name__=="__main__":
    {"public":download,"thermal":layer}[sys.argv[1]](Path(sys.argv[2])/"records",
                       Path(sys.argv[3])if sys.argv[1]=="public"else sys.argv[3])
