"""Assemble the four locked innovation panels without fitting on them."""
import itertools,sys
from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor,as_completed
import h5py
import numpy as np
from .span_data import inventory,request,A
from .curate import Header
from .archive import sha,get,stamp,put
from .cut_data import arrays,store,metadata,fetch,thermal,previous,assemble
from .witness_plan import PANELS,UNITS

CASES=tuple(itertools.product((26000,48000,76000,120000,168000,198000),(.95,1.75,2.5,3.15),range(2)))
COUNTS=(100,48,152,45)
WINDOWS=(900,3456,760,315)
AT=("0625","125","25","50","75")
RAY="https://huggingface.co/datasets/polymathic-ai/rayleigh_taylor_instability/resolve/"
RAY+="75166ae3304f95747519ce35c2e03c0c295a2691/data/train/rayleigh_taylor_instability_At_"


def interface(i):
    return SimpleNamespace(panel="Interface3D",url=RAY+AT[i]+".hdf5",
                           offset=16777216,outside=16777216+9*119*8388608,total=35953573888)


def rthead(root,i):
    f=interface(i)
    p=root/"headers"/f"RT{i}.json"
    if p.is_file():
        assert get(p)["file"]==vars(f)
        return
    stream=Header(f)
    with h5py.File(stream,"r")as h:
        v=h["t0_fields/density"]
        assert v.shape==(9,119,128,128,128)and v.dtype.str=="<f4"
        assert v.id.get_offset()==f.offset and not v.chunks
        t=h["dimensions/time"][:]
        assert t.shape==(119,)and np.all(np.diff(t)>0)
        axes=[str(q)for q in h["dimensions"]]
        dims={a:h["dimensions/"+a][:].tolist()for a in axes if a!="time"}
    put(p,dict(file=vars(f),clock=t.tolist(),coords=dims,head=sha(stream.head),
               ranges=[[s,n,sha(b)]for (s,n),b in sorted(stream.blobs.items())]))


def rtread(root,i,j):
    f=interface(i)
    k=9*i+j
    p=root/"headers"/f"RT{i}.json"
    q=root/"proof"/f"Interface3D{k}.json"
    if q.exists():
        assert get(q)["record"]==stamp(root/"cache"/f"Interface3D{k}.npz")
        return
    meta=get(p)
    assert meta["file"]==vars(f)
    def part(tick):
        start=f.offset+(119*j+tick)*8388608+64*65536
        return request(f.url,start,65536,f.total,tries=6)[0]
    initial=sha(part(0))
    raw=b"".join(part(s)for s in range(54,59))
    x=np.frombuffer(raw,"<f4").reshape(5,128,128)
    t=np.asarray(meta["clock"][54:59],dtype=np.float64)
    c=list(itertools.product((32,96),(48,64,80)))
    rows=arrays([(x,t,1,c,0),(x,t,3,[(64,64)],0)])
    assert np.isfinite(x).all()
    store(root,"Interface3D",k,j,rows,dict(url=f.url,row=j,first=54,plane=64,initial=initial,
            block=sha(raw),clock=t.tolist(),header=stamp(p),setting=i))


def sources():
    for f,_ in inventory():
        if f.panel=="Jump":
            yield "Wave",replace(f,index=16,url=A.url("discontinuous",16,"valid")),range(100)
        if f.panel=="Smoke":yield "Plume",f,range(24,32)


def collect(root,mode,workers=7):
    failed=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        if mode=="header":
            jobs={pool.submit(metadata,root,n,f,ids):(n,f.index) for n,f,ids in sources()}
            jobs.update({pool.submit(rthead,root,i):("Interface3D",i) for i in range(5)})
        else:
            assert mode=="public"
            jobs={pool.submit(fetch,root,n,f,j,24):(n,f.index,j) for n,f,ids in sources()for j in ids}
            jobs.update({pool.submit(rtread,root,i,j):("Interface3D",i,j) for i in range(5)for j in range(9)})
        for i,t in enumerate(as_completed(jobs)):
            try:t.result()
            except Exception as e:
                failed.append(jobs[t])
                print("failed",jobs[t],type(e).__name__,str(e)[:120],flush=True)
            if (i+1)%25==0:print("complete",i+1,len(jobs),flush=True)
    print(mode,"finished",len(jobs)-len(failed),len(failed),flush=True)
    if failed:raise RuntimeError(failed[:5])


def assemble_new(root):
    prior=previous(root.parent.parent)
    for name in ("Wave","Plume"):
        past=get(root.parent/"cut"/"panels"/(name+"Sources.json"))
        prior[name].update(q["proof"]["initial"]for q in past)
    prior["Interface3D"]=set()
    assemble(root,PANELS,COUNTS,UNITS,WINDOWS,prior)


if __name__=="__main__":
    root=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=="thermal":thermal(root,table=CASES,start_seed=8571931,stride=1961)
    elif mode=="assemble":assemble_new(root)
    else:collect(root,mode)
