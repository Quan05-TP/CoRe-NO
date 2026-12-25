"""Curator-only temperature tests. Keep raw initial fields out of the predictor."""
import hashlib
from pathlib import Path
import json,time
import numpy as np
from inverse29 import sampling as S
from . import boussinesq as B

MANTLE="4eefc68938462dcce1a55a6ea1fcf3b8a8b00f76"
EXAMPLE="data/examples/convection_temperature_sequence_01.npy"
EXSHA="d73405dc715412da046d21c9f7d92915ce95231c"
A="SAIL-project/RayleighBenard-Dataset"
K="kong-chenxi/mantle-convection-neural-operators"
WIDTH=(60,40,20)
DX=(30,90,150)
SPANS=(12,30,60)
CUT=240*np.arange(1,6)
DT=.0025
SIZE=112,240


def item(where,repo,revision,rel,sha):
    import requests
    dest=where/rel
    if dest.is_file():
        data=dest.read_bytes()
    else:
        url=f"https://raw.githubusercontent.com/{repo}/{revision}/{rel}"
        for attempt in range(6):
            try:
                r=requests.get(url,timeout=42)
                r.raise_for_status()
                data=r.content
                break
            except requests.RequestException:
                if attempt==5:raise
                time.sleep(2+attempt)
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==sha
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    return dest,hashlib.sha256(data).hexdigest()


def sources(tree):
    assert tree["sha"]==B.SOURCE
    refs={r["path"]:r["sha"]for r in tree["tree"]}
    for seed in B.SEEDS:
        for ra in B.RA:
            rel=B.path(ra,seed)
            yield rel,refs[rel],ra,seed


def reduce_cells(a,width):
    assert a.shape[-2:]==(width,width)
    d=width//20
    z=a.reshape(*a.shape[:-2],20,d,20,d).mean((-3,-1))
    assert np.isfinite(z).all()
    return z


def mantle_layout():
    for width in (240,160,80):
        u=257-width
        for j,(i,h)in enumerate(((0,0),(0,u),(u,0),(u,u),(u//2,u//2))):
            for t,dt in ((0,1),(6,1),(0,2)):
                yield f"Mantle_{width}_{j}_{t}_{dt}",t+np.arange(7)*dt,width,i,h


def mantle(store,dest):
    key="Mantle"
    if S.saved(dest,key):return
    path,digest=item(store,K,MANTLE,EXAMPLE,EXSHA)
    v=np.load(path,allow_pickle=False)
    assert v.shape==(13,257,257) and np.isfinite(v).all()
    data=[]
    ids=[]
    times=[]
    for name,time,width,i,h in mantle_layout():
        data.append(reduce_cells(v[time,i:i+width,h:h+width],width))
        times.append(time)
        ids.append(name)
    S.deposit(dest,key,np.stack(data),ids,np.stack(times),blob=EXSHA,source=MANTLE,
              digest=digest,group=key)
    print("sealed",key,len(ids),flush=True)


def label(ra,seed):
    return f"Benard{ra}_{seed}"


def layout(ra,seed):
    key=label(ra,seed)
    for width in WIDTH:
        for center in DX:
            for gap in SPANS:
                for i,t in enumerate(CUT):
                    name=f"{key}_{width}_{center}_{gap}_{i}"
                    yield name,t+gap*np.arange(-4,3),width,center


def rollout(file,dest,tok,ra,seed,digest):
    key=label(ra,seed)
    if S.saved(dest,key):return
    ticks={j for n,t,w,c in layout(ra,seed) for j in t}
    frames,_=B.simulate(file,ra,ticks,DT,SIZE)
    data=[]
    ids=[]
    times=[]
    for name,time,width,center in layout(ra,seed):
        k=width//2
        m=np.stack([frames[t][30-k:30+k,center-k:center+k]for t in time])
        data.append(reduce_cells(m,width))
        ids.append(name)
        times.append(time)
    assert len(ids)==135 and len(set(ids))==135
    S.deposit(dest,key,np.stack(data),ids,np.stack(times),blob=tok,source=B.SOURCE,
              digest=digest,group=seed,ra=ra,dt=DT,size=SIZE)
    print("sealed",key,len(ids),flush=True)


def reserve(tree,where,dest):
    from concurrent.futures import ThreadPoolExecutor
    tasks=list(sources(tree))
    assert len(tasks)==len({s for _,s,_,_ in tasks})==36
    with ThreadPoolExecutor(4)as pool:
        req=[pool.submit(item,where,A,B.SOURCE,path,h)for path,h,r,k in tasks]
        mantle(where,dest)
        for (path,h,r,k),f in zip(tasks,req):
            file,digest=f.result()
            rollout(file,dest,h,r,k,digest)
