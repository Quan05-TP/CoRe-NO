"""One-way derivation of observation and answer archives from official splits.

The fitting, development and inference entry points never import this reader.
Raw files and every intermediate numerical archive stay on the cluster.
"""
import hashlib,sys,itertools,time
from pathlib import Path
import numpy as np
import h5py
from . import fetch80 as src,layout74 as l
from .registry import ar,save,table

ROOT="release80a"
SCALAR=dict(Phase="phi",Caps="height",Jets="h",Cooling="density",Dry="T")
PANELS=tuple(src.REPOS)


def centers(a,b):
    assert a>=128 and b>=128
    clip=lambda n,k:max(64,min(n-64,n*k//4))
    return sorted({(clip(a,k),clip(b,k))for k in (1,2,3)})


def views(p,i,path):
    if p=="Dry"and not h5py.h5z.filter_avail(32004):
        # Registration is process-local. The other releases use native
        # filters and need no changes to the training environment.
        import hdf5plugin
        if not h5py.h5z.filter_avail(32004):
            raise RuntimeError("LZ4 filter required to decode the original Dry release")
    with h5py.File(path,"r")as h:
        if p=="Air":
            assert len(h)==60
            for j,k in enumerate(sorted(h.keys())):
                ds=h[k]["pressure"]
                assert ds.shape==(101,1,256,256)
                geo=k.split("_Ax")[1]
                assert len(geo)>12
                v=hashlib.sha256(geo.encode()).hexdigest()
                yield j,v,k.split("_")[1],np.asarray(ds[:101,0])
        else:
            f=h["t0_fields/"+SCALAR[p]]
            assert len(f)==1
            t=h["dimensions/time"][:]
            assert len(t)==f.shape[1]and np.all(np.diff(t)>0)
            if p=="Cooling":
                assert f.shape==(1,101,128,128,256)
                yield i,i,i,f[0,:101,64,:,:]
            elif p=="Jets":
                a=int(h.attrs["physics_group_id"])
                yield i,a,a,f[0,:101]
            else:
                s=int(h["scalars/seed"][()])
                controls={"Phase":("epsilon","mean_init","variance","radius"),
                          "Caps":("K","delta"),"Dry":("omega_factor","delta_T_y","delta_theta_z")}
                values=tuple(str(float(h["scalars/"+a][()]))for a in controls[p])
                if p=="Dry":
                    assert f.shape==(1,1461,8,144,288)
                    z=f[0,:101,4]
                else:z=f[0,:101]
                yield i,s,"|".join(values),z


def extract(x,g,a,b):
    assert x.ndim==3
    t=np.arange(28,min(101,len(x)),8)
    assert len(t)>0
    def pick(z):
        i,j,k=np.moveaxis(z,-1,0)
        return x[k,i+a,j+b]
    offs=np.stack((t*0,t*0,t),-1)[:,None,:]
    h=pick(l.past(g)[0])
    q=pick(l.array(g)[0][None]+offs)
    y=pick(l.TARGET[None]+offs)
    assert h.shape==(4060,)and q.shape==(len(t),75)and y.shape==(len(t),32)
    # Common float32 instrument resolution. Air releases double precision.
    # Retain its original measurement also, for a precision sensitivity test.
    raw=np.concatenate((h.ravel(),q.ravel(),y.ravel())).copy()
    assert np.isfinite(raw).all()
    h,q,y=[z.astype("f")for z in (h,q,y)]
    y=y.astype("d")
    return h,q,y[:,16:]-y[:,:16],raw


def derive(root,home,p,verify=True):
    start=time.time()
    index=[]
    packet={g:[]for g in l.GAPS}
    inputs=[]
    for i,v in enumerate(src.catalog(home,p)):
        path=src.file(home,p,i)
        assert path.stat().st_size==v["size"] and (not verify or ar.stamp(path)==v["sha"])
        inputs.append(v)
        for run,group,alt,x in views(p,i,path):
            assert len(x)>28
            assert np.isfinite(x).all()
            t=np.arange(28,min(101,len(x)),8)
            for a,b in centers(*x.shape[-2:]):
                index.append(dict(run=int(run),file=i,cluster=str(group),alt=str(alt),a=a,b=b,
                                  ticks=t.tolist()))
                for g in l.GAPS:packet[g].append(extract(x,g,a,b))
        if not i%10:print("checked",p,i,round(time.time()-start,1),flush=True)
    meta={}
    for g in l.GAPS:
        h,q,z,raw=map(np.stack,zip(*packet[g]))
        assert len(h)==len(index)
        tag=p+str(g)+".npz"
        obs=save(root/"instrument"/tag,h=h,q=q)
        ans=save(root/"answer"/tag,z=z)
        precision=save(root/"precision"/tag,raw=raw)if p=="Air"else ""
        meta[str(g)]=dict(instrument=obs,answer=ans,precision=precision)
    info=dict(study=p,runs=index,sources=inputs,meta=meta)
    ar.put(root/"metadata"/(p+".json"),info)
    print("derived",p,len(inputs),len({r["run"]for r in index}),
          len({r["cluster"]for r in index}),len(index),len(t),round(time.time()-start,2),flush=True)


def check(root):
    result={}
    for p in PANELS:
        f=root/"metadata"/(p+".json")
        d=ar.get(f)
        assert d["study"]==p and len(d["sources"])==src.REPOS[p][2]
        runs=d["runs"]
        assert len({r["run"]for r in runs})==(60 if p=="Air"else len(d["sources"]))
        assert len({(r["run"],r["a"],r["b"])for r in runs})==len(runs)
        assert len({tuple(r["ticks"])for r in runs})==1
        if p=="Jets":assert len({r["cluster"]for r in runs})==16
        for g in l.GAPS:
            for label,sha in d["meta"][str(g)].items():
                if sha:assert ar.stamp(root/label/(p+str(g)+".npz"))==sha
        result[p]=dict(record=ar.stamp(f),n=len(runs),t=len(runs[0]["ticks"]),
                    instrument={k:v["instrument"]for k,v in d["meta"].items()})
    ar.put(root/"inventory.json",result)
    print("inventory",ar.stamp(root/"inventory.json"),flush=True)


if __name__=="__main__":
    job,path,*names=sys.argv[1:]
    home=Path(path)
    root=home/job
    if names==["check"]:check(root)
    else:
        for p in names or PANELS:derive(root,home,p)
        print("end",flush=True)
