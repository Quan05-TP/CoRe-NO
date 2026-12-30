"""Cluster-only curation for the acoustic and convection regression.

Uses the public validation splits. Their repeated use makes this a
development replay. Never mix these outcomes with the four H69 panels.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
from pathlib import Path
import sys
import numpy as np
from reach53 import horizon_data as hd,archive as ar
from . import grid68 as grid
from .vault68 import read_part
from .slice69 import readat

ROOT="well69b"
PANELS=("Scatter","Thermal")
COUNTS=(20,35)
END=tuple(range(32,97,8))
CENTERS=dict(Scatter=((96,160),(96,128,160)),Thermal=((128,384),(40,64,88)))
SPLITS=("pilot","history","extra","answer")
BLOCK=4*1024*1024


def cases():
    for f in hd.inventory():
        if f.panel=="Scatter":
            for j in range(0,100,5):yield f,j
        if f.panel=="Thermal":
            yield f,f.pos%5


def name(f,j):return f.tag+"_"+str(j)


def download(f,a,n):
    url=f.url
    assert url.startswith(hd.WELL)and 0<=a<a+n<=f.size and n<=BLOCK
    return read_part((url.replace("https://huggingface.co/","https://hf-mirror.com/"),url),
                     a,a+n,f.size)


def header(home,f):
    root=home/ROOT
    path=root/"headers"/(f.tag+".json")
    # A previous validated HDF5 header is reusable only at this revision
    # and only when the newly fetched prefix still has the same digest.
    old=home/"field53a"/"headers"/path.name
    if old.exists()and not path.exists():
        h=ar.get(old)
        assert h["file"]==asdict(f)and h["head"]==ar.sha(download(f,0,65536))
        ar.put(path,h)
    if not path.exists():hd.header(root,f)
    v=ar.get(path)
    t=np.asarray(v["clock"])
    assert v["file"]==asdict(f) and t.shape==(f.nt,) and np.all(np.diff(t)>0)
    return ar.stamp(path)


def capture(z,p,g):
    def sample(ix):
        assert ix.shape[-1]==3 and ix.dtype.kind=="i"
        assert np.all(ix>=0) and np.all(ix<np.array((*z.shape[1:],z.shape[0])))
        return readat(z,ix)
    x=grid.layout("Cavity",g)
    h,a,b=grid.source_book("Cavity",g)
    assert h[:,2].max()<min(END)+x[...,2].min()
    s,t=CENTERS[p]
    rows=[]
    for i in s:
        for j in t:
            base=np.array([(i,j,k)for k in END])
            v=sample(x[None]+base[:,None,None])
            y=sample(grid.TARGET[None]+base[:,None]).astype("d")
            u=sample(h+np.array((i,j,0)))
            assert u[a].shape==(32,6,75)and u[b].shape==(32,2,16)
            assert v.shape==(9,6,75) and (v[:,:1,:27]==v[:,:,:27]).all()
            rows.append((v[:,0,:27],u,v[:,:,27:],y[:,16:]-y[:,:16]))
    return dict(zip(SPLITS,map(np.stack,zip(*rows))))


def slice_file(home,f,j,head):
    tag=name(f,j)
    base=home/ROOT
    path=base/"proof"/(tag+".json")
    if not path.exists():
        lo=f.offset+f.nt*f.frame*j
        count=f.frame*(max(END)+1)
        assert lo+count<=f.end
        raw=b"".join(download(f,lo+k,min(count-k,BLOCK))for k in range(0,count,BLOCK))
        z=np.frombuffer(raw,dtype=f.dtype).reshape(max(END)+1,f.h,f.w)
        assert np.isfinite(z).all()
        parts={}
        for g in grid.GAPS:
            for role,arr in capture(z,f.panel,g).items():
                parts[str(g)+role]=ar.pack(base/role/(tag+"_"+str(g)+".npz"),v=arr)
        ar.put(path,dict(revision=f.url.split("/resolve/")[1].split("/")[0],
            start=lo,end=lo+count,sha=ar.sha(raw),row=j,header=head,parts=parts))
    rec=ar.get(path)
    assert rec["row"]==j and rec["header"]==head
    for g in grid.GAPS:
        for role in SPLITS:
            assert ar.stamp(base/role/(tag+"_"+str(g)+".npz"))==rec["parts"][str(g)+role]
    return tag,rec


def curate(home,workers=5):
    base=home/ROOT
    assert [sum(f.panel==p for f,_ in cases())for p in PANELS]==list(COUNTS)
    files={f.tag:f for f,_ in cases()}
    records={}
    with ThreadPoolExecutor(max_workers=workers)as pool:
        tasks={pool.submit(header,home,f):f for f in files.values()}
        heads={}
        for i,job in enumerate(as_completed(tasks)):
            f=tasks[job]
            heads[f.tag]=job.result()
            print("header",i+1,f.tag,flush=True)
        tasks=[pool.submit(slice_file,home,f,j,heads[f.tag])for f,j in cases()]
        for i,job in enumerate(as_completed(tasks)):
            tag,rec=job.result()
            records[tag]=rec
            print("record",i+1,tag,flush=True)
    assert len({r["sha"]for r in records.values()})==len(records)==sum(COUNTS)
    dst=base/"inventory.json"
    ar.put(dst,dict(records=records,centers=CENTERS,end=END,
                    prices={str(g):grid.prices("Cavity",g)for g in grid.GAPS}))
    print("H69B inputs",ar.stamp(dst),flush=True)


def get(home,inventory,p,g,role):
    assert p in PANELS and g in grid.GAPS and role in SPLITS
    base=home/ROOT
    xs=[]
    for f,j in cases():
        if f.panel!=p:continue
        tag=name(f,j)
        h=inventory["records"][tag]["parts"][str(g)+role]
        xs.append(ar.load(base/role/(tag+"_"+str(g)+".npz"),h)["v"])
    q=np.concatenate(xs)
    assert len(q)==6*COUNTS[PANELS.index(p)]and np.isfinite(q).all()
    return q


if __name__=="__main__":
    curate(Path(sys.argv[1]))
