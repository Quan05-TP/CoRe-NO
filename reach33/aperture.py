"""Revisit only the already released Roll inputs from H29.

Change the physical width at constant grid count, camera center and clock.
The vertical span covers both plates. Use eight cyclic translations per
section. The same 6 simulation runs remain the independent groups.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from inverse29 import plumes as P, sampling
from observatory.h15.ranges import sha,request,npfile

WIDTHS=(64,48,32,20)
CENTERS=((0,0),(8,16),(16,32),(24,48),(32,8),(40,24),(48,40),(56,56))


def extract(a,q):
    assert a.shape==(7,64,64,32)
    out=[]
    for x,y in CENTERS:
        u=np.roll(a,(-x,-y),axis=(1,2))
        hor=np.stack([u[...,l:l+2].mean(-1)for l in (12,18)])
        vert=np.stack([u[:,:,j,:]for j in (16,48)])
        parts=[]
        for width in WIDTHS:
            m=sampling.uniform(width)
            s=slice(32-width//2,32+width//2)
            h=m@hor[:,:,s,s]@m.T
            v=m@vert[:,:,s,:]@q.T
            parts.append(np.concatenate([h,v]))
        out.append(np.stack(parts))
    return np.asarray(out,dtype="f4")


def read(job):
    old,out,q,j,k,i=job
    key=f"Roll{j}{k:02}"
    dst=out/(key+".npz")
    f=json.loads((old/"records"/"index"/(key+".json")).read_bytes())
    meta=f["facts"]
    assert meta["index"]==i and meta["oid"]==P.OID and meta["channel"]==P.TEMP
    if dst.exists():return key
    frames=[]
    for t,h in enumerate(meta["raw"]):
        raw=request(P.URL,P.offset(i+t),P.LENGTH,P.TOTAL)[0]
        assert sha(raw)==h
        frames.append(np.frombuffer(raw,"<f4").reshape(64,64,32))
    a=extract(np.stack(frames),q)
    assert a.shape==(len(CENTERS),len(WIDTHS),4,7,20,20)
    x=sampling.history(a[0,0])
    y=np.diff(a[0,0,:,-5:,8:12,5:15],axis=1).reshape(4,160)
    for where,v in (("observed",x),("sealed",y)):
        src=old/"records"/where/(key+".npz")
        assert sha(src.read_bytes())==f[where]
        with np.load(src)as z:assert np.array_equal(v,z["data"])
    npfile(dst,images=a,run=j,start=i)
    print("reproduced",key,i,flush=True)
    return key


def run(old,out,workers=2):
    assert old.name=="CoReNO-H29"
    h=json.loads((old/"chains.json").read_bytes())
    assert h["source"]==P.URL
    q=P.header(old)
    tasks=[(old,out,q,j,k,i)for j,k,i in P.indices(h["boundaries"])]
    assert len(tasks)==96
    with ThreadPoolExecutor(workers)as pool:
        assert len(set(pool.map(read,tasks)))==96
    print("complete",len(tasks),flush=True)


def windows(out):
    for j in range(6):
        for k in range(16):
            with np.load(out/f"Roll{j}{k:02}.npz")as a:
                assert a["run"]==j
                yield a["images"]
