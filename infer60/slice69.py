"""H69 archive custodian. The only route to the withheld answers is scoring."""
from pathlib import Path
import sys,re
import numpy as np
import h5py
from reach53 import archive as ar
from .grid69 import (PANELS,SIZE,GRID,PROXIES,HISTORY,gaps,plans,prices,queries,source_book,
                     centers,key,layout,PITCH,RUNS)
from .vault69 import ROOT as VAULT,VORTEX,checked_tensor,RD,RX,FOLDER as RDFOLDER

FOLDER="stage69a"
SPLIT="split69a"
INDEX=dict(Wave="ffe1baf4970c77896f8cd5ce54d4b28895a99b0063947c81f257e3594e9eb372",
           Heat="e30ea76b615d8a6a68d1cc34f3bcbee929afe3214e0da46c23ddfeac5e708f84",
           Reaction="d5fec7ef913c45aa5af1180e5074135d1ee6bc6482c81ce311b5abac4a22b76e",
           Vortex="83337ed02b372ee13939a215052e1833bba4d228f097dd73b99a3f5d2f440ea1")


def digest(x):return ar.sha(np.ascontiguousarray(x).tobytes())


def records(home,p):
    path=home/VAULT/(p+".json")
    index=home/VAULT/(p+"_index.json")
    assert ar.stamp(index)==INDEX[p]
    docs=ar.get(index)
    entries=ar.get(path)
    assert len(entries)==dict(Wave=20,Heat=40,Reaction=12,Vortex=1)[p]
    for j,m in enumerate(entries):
        f=home/VAULT/p/m["file"]
        h=m["sha256"]
        assert f.stat().st_size==m["size"]and ar.stamp(f)==h
        if p in ("Heat","Wave"):
            pin=[r for k in sorted(docs)for r in docs[k]["members"]][j]
            assert m==dict(**pin,sha256=h)
            a=checked_tensor(f.read_bytes())
            yield a[::PITCH[p]],dict(group=j,family=m["op"],origin=h)
        elif p=="Vortex":
            assert VORTEX[-1]==h and VORTEX[-2]==m["size"]and VORTEX[2].endswith("/"+m["file"])
            a=np.load(f,mmap_mode="r",allow_pickle=False)
            assert a.shape==(30,201,2,160,160) and a.dtype==np.float64
            for i in range(30):yield a[i,:,0],dict(group=i,family=i,origin=h)
        else:
            assert p=="Reaction" and docs["n"]==153
            assert docs["values"][j]==[RD,RX,RDFOLDER+"/"+m["file"],m["size"],h]
            assert re.fullmatch(r"2D_diff-react_Du=[0-9.]+_Dv=[0-9.]+_k=[0-9.]+[.]h5",m["file"])
            with h5py.File(f,"r")as data:
                assert sorted(data.keys())==[f"{i:04d}"for i in range(5)]
                for i,k in enumerate(sorted(data)):
                    q=data[k]["data"]
                    assert q.shape==(101,128,128,2)and q.dtype==np.float32
                    yield q[:,:,:,0],dict(group=j*5+i,family=j,origin=h)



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
    assert len(docs)==RUNS[p]==len({q["digest"]for q in docs}) and len(docs)>1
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
            info[fld]=ar.pack(home/(fld+"69a")/(k+".npz"),v=values)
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
    assert len(cases)==150
    f=root/"manifest.json"
    ar.put(f,result)
    print("inventory",len(cases),len(result),ar.stamp(f),flush=True)


if __name__=="__main__":
    root,panel=Path(sys.argv[1]),sys.argv[2]
    if panel=="seal":assemble(root)
    else:materialize(root,panel)
