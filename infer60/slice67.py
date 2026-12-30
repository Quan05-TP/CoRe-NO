"""Cluster custodian. No query label path is imported by the learners."""
from pathlib import Path
import sys,json
from collections import Counter
import numpy as np
import h5py
from reach53 import archive as ar
from .vault67 import ROOT,EXPECTED
from .grid67 import (VAULT,PANELS,SIZE,RUNS,GRID,CAL,SHIFTS,PROXIES,HISTORY,gaps,plans,prices,
                    queries,source_book,centers,tally,key,layout)

FOLDER="stage67a"
SPLIT="split67a"


def raw(home,p):
    root=home/ROOT
    assert ar.stamp(root/"manifest.json")==VAULT
    book=ar.get(root/"manifest.json")
    assert ar.stamp(root/(p+".json"))==book[p]
    files=ar.get(root/(p+".json"))
    assert len(files)==EXPECTED[p]
    return [(root/p/q["file"],q["sha"])for q in files]


def checkfile(f,h):
    assert ar.stamp(f)==h


def digest(x):
    return ar.sha(np.ascontiguousarray(x).tobytes())


def sphere(home,lane):
    for i,(f,h)in enumerate(raw(home,"Sphere")):
        if i%8!=lane:continue
        checkfile(f,h)
        with h5py.File(f,"r")as src:
            seed,ratio,kappa=(float(np.asarray(src["scalars/"+k][()]).item())
                              for k in ("seed","r_over_lambda","kappa_lambda"))
            a=src["t0_fields/vorticity"][0]
            assert int(seed)==seed and np.isfinite([ratio,kappa]).all()
        yield i,a,dict(origin=h,group=int(seed),family=[ratio,kappa])


def flow(home,p):
    j=0
    for f,h in raw(home,p):
        checkfile(f,h)
        split=f.stem
        with np.load(f,allow_pickle=False)as r:
            def read(k):return r[split+"__"+k]
            if p=="Channel":
                a=read("fields")
                assert a.shape==({"test_same_family":12,"test_unseen_sinusoid":8,
                      "test_unseen_edge_steps":6}[split],101,4,128,32)
                for i in range(len(a)):
                    yield j,a[i,:,3],dict(origin=h,group=j,family=split,index=i)
                    j+=1
            elif p=="Wake":
                tags=read("Re").reshape(-1)
                snap=read("vorticity")
                assert snap.shape==(240,240,100)and tags.size==240
                assert np.array_equal(np.unique(tags),[40,70,100])
                for re in (40,70,100):
                    ix=np.flatnonzero(tags==re)
                    assert len(ix)==80 and (np.diff(ix)==1).all()
                    yield j,snap[ix],dict(origin=h,group=j,family=str(re))
                    j+=1
            else:
                assert p=="Accretion"
                q=read("log10_rho_q")
                assert q.shape==SIZE[p] and q.dtype==np.uint16
                a=-8.+q.astype(np.float64)*(9./65535)
                yield j,a,dict(origin=h,group=j,family=split)
                j+=1
    assert j==RUNS[p]


def source(home):
    (f,h),=raw(home,"Source")
    checkfile(f,h)
    with h5py.File(f,"r")as src:
        pts=np.round(src["common/temperature_dof_coordinates_m"][:],10)
        x,y=(np.unique(v,return_inverse=True)[1]for v in pts.T)
        assert (len(set(x)),len(set(y)))==(37,25)
        pos=np.ravel_multi_index((x,y),(37,25))
        assert len(np.unique(pos))==len(pos)==925
        idx=np.argsort(pos)
        meta={}
        for a in sorted(src["trajectories"]):
            rec=json.loads(src["trajectories"][a].attrs["record_json"])
            if rec["split"]=="test":
                meta.setdefault(str(rec["scenario_id"]),[]).append(a)
        assert len(meta)==8 and set(map(len,meta.values()))=={3}
        for k,group in enumerate(sorted(meta)):
            before=set()
            for j,a in enumerate(meta[group]):
                v=src["trajectories"][a]["temperature_history_k"][:]
                assert v.shape==(61,925) and v.dtype==np.float64
                old=digest(v[:31])
                before.add(old)
                yield k*3+j,v[:,idx].reshape(SIZE["Source"]),dict(origin=h,group=k,family=j,
                           prefix=old,scenario=group,record=a)
            assert len(before)==1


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
        ar.put(part,dict(panel=p,run=j,files=tags,metadata=scope,digest=zh))
    q=ar.get(part)
    assert q["run"]==j and q["panel"]==p and q["metadata"]==scope and q["digest"]==zh
    for name,h in q["files"].items():checkfile(dst/name,h)
    print("input",p,j,flush=True)


def materialize(home,slot):
    assert slot in range(8)
    for i,p in enumerate(PANELS[1:]):
        if i!=slot:continue
        for j,z,scope in (source(home)if p=="Source"else flow(home,p)):
            save_one(home,p,j,z,scope)
    for j,z,scope in sphere(home,slot):save_one(home,"Sphere",j,z,scope)
    print("end",slot,flush=True)

def assemble(home):
    """Join only within a panel. Store the labels under a disjoint path."""
    accum={}
    seen=set()
    for p in PANELS:
        part=[home/FOLDER/p/str(i)for i in range(RUNS[p])]
        docs=[ar.get(q/"record.json")for q in part]
        for i,z in enumerate(docs):
            assert z["run"]==i and z["panel"]==p and z["digest"]not in seen
            seen.add(z["digest"])
        records=[z["metadata"]for z in docs]
        groups=[z["group"]for z in records]
        families=[z["family"]for z in records]
        if p=="Sphere":
            assert len(set(groups))==36 and len(set(map(tuple,families)))==19
        if p=="Channel":assert sorted(Counter(families).values())==[6,8,12]
        if p=="Source":
            assert len(set(z["prefix"]for z in records))==8
            for i in range(8):
                assert len({z["prefix"]for z in records if z["group"]==i})==1
                assert groups.count(i)==3
        panel=home/SPLIT/(p+".json")
        ar.put(panel,docs)
        def cat(field,g):
            file=field+str(g)+".npz"
            return np.concatenate([ar.load(q/file,z["files"][file])["v"]for q,z in zip(part,docs)])
        for g in gaps(p):
            k=key(p,g)
            info=dict(panel=p,gap=g,count=tally(p),origins=ar.stamp(panel),
                      runs=len(docs),centers=len(centers(p)),steps=len(GRID[p][2]),
                      layout=digest(layout(p,g)),price=prices(p,g))
            for field,shape in (("pilot",(27,)),("extra",(6,48)),("answer",(16,))):
                v=cat(field,g)
                assert v.shape==(tally(p),*shape)and np.isfinite(v).all()
                assert v.dtype==(np.float64 if field=="answer"else np.float32)
                info[field]=ar.pack(home/(field+"67a")/(k+".npz"),v=v)
            if p in HISTORY:
                v=cat("history",g)
                book=source_book(p,g)
                assert v.shape==(RUNS[p]*len(centers(p)),len(book[0]))
                assert v.dtype==np.float32 and np.isfinite(v).all()
                info["history"]=ar.pack(home/"history67a"/(k+".npz"),v=v)
                info["coordinates"]=[digest(a)for a in book]
            accum[k]=info
            print("joined",k,tally(p),info["price"]["unique_history"],flush=True)
    f=home/SPLIT/"manifest.json"
    ar.put(f,dict(vault=VAULT,blocks=accum))
    print("inventory",ar.stamp(f),len(accum),flush=True)


if __name__=="__main__":
    role,j,root=sys.argv[1:]
    if role==FOLDER:materialize(Path(root),int(j))
    elif role==SPLIT:assemble(Path(root))
    else:raise ValueError(role)
