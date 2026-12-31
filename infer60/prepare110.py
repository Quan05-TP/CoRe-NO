"""Cluster-side extraction for the five additional public panels."""
from pathlib import Path
import sys,time
import h5py,numpy as np
from . import fetch110 as f, prepare80 as core
from .registry import ar,save
ROOT="release110a"
LABELS=tuple(sorted(f.REPOS))
GAPS=(14,4)


def stamp(x):
    return ar.sha(np.asarray(x,dtype="<f4",order="C").tobytes())


def phases(file):
    import pyarrow.parquet as pq
    dataset=pq.ParquetFile(file)
    assert dataset.metadata.num_rows==20200
    assert dataset.schema.names[:2]==["sample_id","time_step"]
    count=0
    used=set()
    for block in dataset.iter_batches(101,columns=["sample_id","time_step","readings"],
                                      use_threads=False):
        step=block.column(1).to_numpy()
        run=block.column(0).to_numpy()
        assert len(step)==101 and np.all(np.diff(step)==1) and len(set(run))==1
        j=int(run[0])
        assert j not in used
        used.add(j)
        values=block.column(2).flatten().to_numpy().reshape(101,128,128,4)
        assert np.isfinite(values).all()
        x=values[...,0]
        yield j,j,x
        count+=1
    assert count==200


def views(file,p,i):
    if p=="Actuated":yield from phases(file)
    elif p=="Forced":
        z=np.load(file,allow_pickle=False,mmap_mode="r")
        assert z.shape==(64,200,256,256) and z.dtype==np.float32
        for j in range(64):yield j,j,z[j,:101]
    else:
        with h5py.File(file,"r")as h:
            if p=="Bump":
                z=h["valid/u"]
                assert z.shape==(64,101,256,256,3)
                t=h["valid/t"][:]
                assert np.all(np.diff(t,axis=-1)>0)
                for j in range(64):yield j,j,z[j,:101,:,:,0]
            elif p=="Shock":
                assert len(h)==32
                for j,k in enumerate(sorted(h.keys())):
                    x=h[k]["Pressure"]
                    assert x.shape==(61,1,128,256)
                    yield j,j,x[:,0]
            else:
                assert p=="Interface"
                x=h["t0_fields/density"]
                assert x.shape==(2,119,128,128,128)
                assert np.all(np.diff(h["dimensions/time"][:])>0)
                for j in range(2):yield 2*i+j,j,x[j,:101,64,:,:]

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
                records.append(dict(run=j,cluster=group,alt=i if p=="Interface"else j,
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
        assert len(set(v["run"]for v in rows))==dict(Actuated=200,Shock=32,
                   Interface=10,Forced=64,Bump=64)[p]
        assert len({tuple(t["ticks"])for t in rows})==1
        for g,meta in z["meta"].items():
            for kind,key in meta.items():assert ar.stamp(root/kind/(p+g+".npz"))==key
        inv[p]=dict(record=ar.stamp(f0),n=len(rows),t=len(rows[0]["ticks"]),
                instrument={g:m["instrument"]for g,m in z["meta"].items()})
        print(p,len(rows),len(rows[0]["ticks"]),len({u["cluster"]for u in rows}),
              len({u["initial"]for u in rows}),z["duplicates"],flush=True)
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
