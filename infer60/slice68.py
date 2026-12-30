"""Custodian of H68. No learner uses the answers or archive metadata."""
from pathlib import Path
import sys,re
import numpy as np
import h5py
from reach53 import archive as ar
from . import grid68 as book
from .grid68 import (PANELS,SIZE,GRID,PROXIES,HISTORY,gaps,plans,prices,queries,source_book,
             centers,key,layout,PITCH)
from .vault68 import FOLDER as VAULT,PIN,CAVITY

FOLDER="stage68a"
SPLIT="split68a"


def digest(x):return ar.sha(np.ascontiguousarray(x).tobytes())


def records(home,p):
    path=home/VAULT/(p+".json")
    entries=ar.get(path)
    assert len(entries)==(30 if p=="Cavity"else 1)
    for j,m in enumerate(entries):
        f=home/VAULT/p/m["file"]
        assert f.stat().st_size==m["size"]and ar.stamp(f)==m["sha256"]
        if p!="Cavity":assert m["sha256"]==PIN[p][-1]
        if p=="Dispersive":
            import pyarrow.parquet as pq
            a=pq.read_table(f,columns=["data"])["data"]
            assert len(a)==150
            for i,v in enumerate(a):
                u=np.asarray(v.as_py(),dtype=np.float32).reshape(32,128,128)
                yield u,dict(group=i,family=i,origin=m["sha256"])
        elif p=="Cavity":
            assert m["file"]in CAVITY
            match=re.fullmatch(r"numpy_Bx_(0[.]\d+)_Re_(\d+)[.]npy",m["file"])
            a=np.load(f,mmap_mode="r",allow_pickle=False)
            assert a.shape==(2000,128,128,4)
            yield a[::8,:,:,2],dict(group=j,family=match[1],reynolds=int(match[2]),origin=m["sha256"])
        else:
            assert p=="Shock"
            yield from pressure(f,m["sha256"])


def pressure(f,origin):
    with h5py.File(f,"r")as data:
        assert len(data)==20
        for i,k in enumerate(sorted(data)):
            m=re.match(r"(\d+)_Mas(1[.]10|2[.]30)_sb([1-5])_",k)
            assert m and int(m[1])==i
            q=data[k]["pressure"]
            assert q.shape==(101,1,256,256)
            yield q[:,0],dict(group=i,family=m[2],bubbles=int(m[3]),origin=origin)


def checkfile(f,h):
    assert ar.stamp(f)==h


def readat(v,a):
    return v[a[...,2],a[...,0],a[...,1]]


def capture(z,p,g):
    """Expose just a union of *exterior* measurements per support task."""
    rows=[]
    support=[]
    for i,j in centers(p):
        x,y=queries(p,g,(i,j))
        v=readat(z,x).astype("f")
        t=readat(z,y).astype("d")
        assert np.all(v[:,:1,:27]==v[:,:,:27]) and v.shape[1:]==(6,75)
        assert t.shape==(len(v),32)
        if p in HISTORY:
            offsets,a,b=source_book(p,g)
            proxy=readat(z,offsets+np.array((i,j,0))).astype("f")
            assert proxy.ndim==1 and len(proxy)==prices(p,g)["unique_history"]
            assert proxy[a].shape==(PROXIES,6,75)and proxy[b].shape==(PROXIES,2,16)
            support.append(proxy)
        rows.append((v[:,0,:27],v[:,:,27:],t[:,16:]-t[:,:16]))
    fields=dict(zip(("pilot","extra","answer"),map(np.concatenate,zip(*rows))))
    if p in HISTORY:fields["history"]=np.stack(support)
    assert all(np.isfinite(v).all()for v in fields.values())
    return fields


def save_one(home,p,j,z,scope):
    assert z.shape==SIZE[p] and np.isfinite(z).all()
    dst=home/FOLDER/p/str(j)
    zh=digest(z)
    part=dst/"record.json"
    if not part.exists():
        tags={}
        for g in gaps(p):
            values=capture(z,p,g)
            for field,v in values.items():
                name=field+str(g)+".npz"
                tags[name]=ar.pack(dst/name,v=v)
        ar.put(part,dict(panel=p,run=j,files=tags,metadata=scope,digest=zh,initial=digest(z[0])))
    q=ar.get(part)
    assert q["run"]==j and q["panel"]==p and q["metadata"]==scope and q["digest"]==zh
    for name,h in q["files"].items():checkfile(dst/name,h)
    print("input",p,j,flush=True)



def materialize(home,p):
    assert p in PANELS
    paths=[]
    for i,(z,m)in enumerate(records(home,p)):
        assert z.shape==SIZE[p]and np.isfinite(z).all()
        save_one(home,p,i,z,m)
        paths.append(home/FOLDER/p/str(i))
    docs=[ar.get(d/"record.json")for d in paths]
    assert len(docs)==len({q["digest"]for q in docs}) and len(docs)>1
    n0=len({q["initial"]for q in docs})
    root=home/SPLIT
    panel=root/(p+".json")
    ar.put(panel,docs)
    results={}
    for g in gaps(p):
        k=key(p,g)
        info=dict(panel=p,gap=g,pitch=PITCH[p],origins=ar.stamp(panel),runs=len(docs),
             unique_initials=n0,centers=len(centers(p)),steps=len(GRID[p][2]),
             layout=digest(layout(p,g)),price=prices(p,g),source=ar.stamp(home/VAULT/(p+".json")))
        n=info["runs"]*info["centers"]
        m=info["count"]=n*info["steps"]
        ref,x,y=source_book(p,g)
        info["coordinates"]=[digest(a)for a in (ref,x,y)]
        for fld,shape in (("history",(n,len(ref))),("pilot",(m,27)),("extra",(m,6,48)),("answer",(m,16))):
            file=fld+str(g)+".npz"
            values=np.concatenate([ar.load(path/file,d["files"][file])["v"]for path,d in zip(paths,docs)])
            assert values.shape==shape
            assert values.dtype==(np.float64 if fld=="answer"else np.float32)
            info[fld]=ar.pack(home/(fld+"68a")/(k+".npz"),v=values)
        results[k]=info
    z=root/(p+"_inventory.json")
    ar.put(z,results)
    print("end",p,len(docs),n0,m,ar.stamp(z),flush=True)


def assemble(home):
    root=home/SPLIT
    result={}
    cases=set()
    for p in PANELS:
        q=ar.get(root/(p+"_inventory.json"))
        assert set(q)=={key(p,g)for g in gaps(p)}
        for v in ar.get(root/(p+".json")):
            assert v["digest"]not in cases
            cases.add(v["digest"])
        result.update(q)
    f=root/"manifest.json"
    ar.put(f,result)
    print("inventory",len(cases),len(result),ar.stamp(f),flush=True)


if __name__=="__main__":
    root,panel=Path(sys.argv[1]),sys.argv[2]
    if panel=="seal":assemble(root)
    else:materialize(root,panel)
