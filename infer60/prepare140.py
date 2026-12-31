"""Cluster-side extraction for the the PyFR and vorticity panels."""
from pathlib import Path
import sys,time
import h5py,numpy as np
from . import fetch140 as f, prepare80 as core
from .registry import ar,save
ROOT="release140a"
LABELS=tuple(sorted(f.REPOS))
GAPS=(14,4)


def stamp(x):
    return ar.sha(np.asarray(x,dtype="<f4",order="C").tobytes())


def views(file,p,i):
    if p in ("Wake","Layer"):
        a=np.load(file,mmap_mode='r',allow_pickle=False)
        assert a.shape==((41,4,128,128)if p=="Wake"else(101,5,128,128))
        assert a.dtype==np.float32
        # Transverse velocity for both regimes. Ignore metadata, masks and
        # all other channels even where velocity vanishes inside the obstacle.
        yield i,i,a[:,2]
    else:
        with h5py.File(file,"r")as h:
            group=h["test"if p=="Vort"else"train"]
            a=group["states"]
            seed=group["seed"][:]
            assert a.shape==((1200 if p=="Vort"else 120),1,128,128,30)
            assert a.dtype==np.float32 and seed.shape==(len(a),)
            for j in range(len(a)):
                yield j,int(seed[j]),np.moveaxis(a[j,0],2,0)


def derive(home,root,p):
    assert p in LABELS
    start=time.time()
    inputs=f.catalog(home,p)
    stack={g:[]for g in GAPS}
    records=[]
    for i,v in enumerate(inputs):
        path=f.file(home,p,i)
        assert path.stat().st_size==v["size"]and ar.stamp(path)==v["sha"]
        for j,group,z in views(path,p,i):
            assert np.isfinite(z).all()
            ticks=list(range(28,min(101,len(z)),8))
            y0=stamp(z[0])
            addresses=core.centers(*z.shape[-2:])
            for a,b in addresses:
                records.append(dict(run=j,cluster=group,alt=j,
                           file=i,ticks=ticks,a=a,b=b,initial=y0))
                for g in GAPS:stack[g].append(core.extract(z,g,a,b)[:3])
        print("verified",p,i,len(records),round(time.time()-start,2),flush=True)
    support={}
    duplicates={}
    for g in GAPS:
        h,q,y=map(np.stack,zip(*stack[g]))
        assert h.dtype==q.dtype==np.float32 and y.dtype==np.float64
        assert len(h)==len(records)
        tag=p+str(g)+".npz"
        obs=save(root/"instrument"/tag,h=h,q=q)
        answer=save(root/"answer"/tag,z=y)
        support[str(g)]=dict(instrument=obs,answer=answer)
        ins=[stamp(np.concatenate((a,b.ravel())))for a,b in zip(h,q)]
        for row,key in zip(records,ins):row["signature"+str(g)]=key
        duplicates[str(g)]=len(ins)-len(set(ins))
    report=dict(study=p,runs=records,meta=support,sources=inputs,duplicates=duplicates)
    ar.put(root/"metadata"/(p+".json"),report)
    print("derived",p,len(records),len(set(v["run"]for v in records)),
          len(set(v["initial"]for v in records)),duplicates,len(ticks),flush=True)


def check(home,root):
    inv={}
    for p in LABELS:
        f0=root/"metadata"/(p+".json")
        z=ar.get(f0)
        assert z["study"]==p and z["sources"]==f.catalog(home,p)
        rows=z["runs"]
        assert len({(v["run"],v["a"],v["b"])for v in rows})==len(rows)
        assert len(set(v["run"]for v in rows))==dict(Wake=30,Layer=10,Vort=1200,Ood=120)[p]
        assert len({tuple(t["ticks"])for t in rows})==1
        for g,meta in z["meta"].items():
            for kind,key in meta.items():assert ar.stamp(root/kind/(p+g+".npz"))==key
        inv[p]=dict(record=ar.stamp(f0),n=len(rows),t=len(rows[0]["ticks"]),
                instrument={g:m["instrument"]for g,m in z["meta"].items()})
        print(p,len(rows),len(rows[0]["ticks"]),len({u["cluster"]for u in rows}),
              len({u["initial"]for u in rows}),z["duplicates"],flush=True)
    # Any shared initial field across the two vorticity releases makes
    # their generalization claims dependent even when the later path differs.
    sources={}
    for p in LABELS:
        sources[p]=ar.get(root/"metadata"/(p+".json"))["runs"]
    for p in ("Wake","Vort"):
        q="Layer"if p=="Wake"else"Ood"
        for k in ("initial","signature14","signature4","cluster"):
            a={u[k]for u in sources[p]}
            b={u[k]for u in sources[q]}
            print("overlap",p,q,k,len(a&b))
    ar.put(root/"inventory.json",inv)
    print("locked",ar.stamp(root/"inventory.json"),flush=True)


if __name__=="__main__":
    job,path,*args=sys.argv[1:]
    assert job==ROOT
    home=Path(path)
    root=home/job
    if args==["check"]:check(home,root)
    else:
        for d in ("instrument","answer","metadata"):(root/d).mkdir(parents=True,exist_ok=True)
        for p in args or LABELS:derive(home,root,p)
        print("end",flush=True)
