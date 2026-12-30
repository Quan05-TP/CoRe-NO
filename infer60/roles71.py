"""Cold-start open-channel PIV validation at two sampling intervals."""
from pathlib import Path
import sys, time
import numpy as np
from scipy.io import loadmat, whosmat
from . import fetch71 as public, grid68 as grid
from .vault68 import digest
from .book70 import ar, save, checked, table
from .holdout70 import ROLES
from .slice69 import readat

FOLDER="split71a"
FILES=tuple(public.FILES)
SPEED=(1,4)
GAPS=grid.GAPS
PLANS=tuple((s,g) for s in SPEED for g in GAPS)
END={1:np.arange(64,5000,64),4:np.arange(32,1250,16)}
WEIGHTS="f44a6aedeb137f7ac72c9534b1d6220997ae6ba6efe3fcda0e842d5a6741dc8d"


def tag(s,g):
    assert (s,g) in PLANS
    return f"dt{s}_r{g}"


def path(home,s,g,role):
    assert role in ROLES
    return home/FOLDER/(tag(s,g)+"_"+role+".npz")


def holes(z):
    n,l,t=z.shape
    assert n>=232 and l>=36 and t==5000
    return [(n*i//4,l//2) for i in (1,2,3)]


def capture(z,center,s,g):
    f=np.moveaxis(z[:,:,::s],2,0)
    n=len(END[s])
    xy=np.asarray(center)
    loc=np.concatenate((np.broadcast_to(xy,(n,2)),END[s][:,None]),1)
    def take(ij):
        assert np.all(ij>=0) and (ij<np.array([*f.shape[1:],len(f)])).all()
        return np.asarray(readat(f,ij),dtype="f")
    plan=grid.layout("Cavity",g)
    old,a,c=grid.source_book("Cavity",g)
    assert old[:,2].max()<END[s].min()+plan[...,2].min()
    history=take(old+np.append(xy,0))
    assert history[a].shape==(32,6,75) and history[c].shape==(32,2,16)
    curr=take(plan[None]+loc[:,None,None])
    answer=take(grid.TARGET[None]+loc[:,None]).astype("d")
    np.testing.assert_array_equal(curr[:,:1,:27].repeat(6,1),curr[:,:,:27])
    with np.errstate(invalid="ignore"):
        delta=answer[:,16:]-answer[:,:16]
    return dict(pilot=curr[:,0,:27],extra=curr[:,:,27:],history=history,answer=delta)


def source(home,i):
    root=home/public.SOURCE
    f=root/FILES[i]
    size,md5=public.FILES[f.name]
    assert f.is_file() and f.stat().st_size==size and digest(f,"md5")==md5
    header={k:(shape,t)for k,shape,t in whosmat(f)}
    shape,dtype=header["u"]
    assert len(shape)==3 and 232<=shape[0]<512 and 36<=shape[1]<256 and shape[2]==5000
    assert dtype=="double"
    z=loadmat(f,variable_names=["u"],verify_compressed_data_integrity=True)["u"]
    assert z.shape==shape and z.dtype==np.float64
    return z,dict(file=f.name,sha=ar.stamp(f),size=size,md5=md5,shape=list(shape))


def stage(home,i):
    assert i in range(len(FILES))
    root=home/FOLDER/str(i)
    root.mkdir(parents=True,exist_ok=True)
    f=root/"observation.json"
    if f.exists():
        doc=ar.get(f)
        assert doc["file"]==FILES[i] and doc["sha"]==ar.stamp(home/public.SOURCE/FILES[i])
        return doc
    start=time.monotonic()
    z,doc=source(home,i)
    payload={}
    missing=[]
    for j,xy in enumerate(holes(z)):
        for s in SPEED:
            blocks={g:capture(z,xy,s,g)for g in GAPS}
            valid=all(np.isfinite(v).all()for one in blocks.values() for v in one.values())
            for g,one in blocks.items():
                count={k:int(np.count_nonzero(~np.isfinite(v)))for k,v in one.items()}
                missing.append(dict(run=i,hole=j,x=xy[0],y=xy[1],stride=s,gap=g,
                                    included=int(valid),**count))
                if valid:
                    for k,v in one.items():
                        payload[tag(s,g)+"_"+str(j)+"_"+k]=v
    del z
    doc.update(missing=missing)
    doc["payload"]=save(root/"blocks.npz",**payload)
    ar.put(f,doc)
    print("stage",i,doc["shape"],sum(v["included"]for v in missing),round(time.monotonic()-start,2),flush=True)
    return doc


def seal(home):
    root=home/FOLDER
    docs=[stage(home,i)for i in range(6)]
    inventory=checked(home/public.SOURCE/"public.json",ar.stamp(home/public.SOURCE/"public.json"))
    for d in docs:
        assert d["sha"]==inventory[d["file"]]["sha256"]
    runs=[ar.load(root/str(i)/"blocks.npz",d["payload"])for i,d in enumerate(docs)]
    missing=[r for d in docs for r in d["missing"]]
    table(root/"missing.csv",missing)
    book={}
    for s,g in PLANS:
        name=tag(s,g)
        chosen=[(r["run"],r["hole"])for r in missing if r["stride"]==s and r["gap"]==g and r["included"]]
        assert chosen
        entry=dict(locations=chosen,end=END[s].tolist())
        for k in ROLES:
            vals=np.stack([runs[i][name+"_"+str(j)+"_"+k]for i,j in chosen])
            entry[k]=save(path(home,s,g,k),v=vals)
        book[name]=entry
        print(name,len(chosen),len(END[s])*len(chosen),flush=True)
    out=root/"inventory.json"
    ar.put(out,dict(docs=docs,book=book,weights=WEIGHTS,public=ar.stamp(home/public.SOURCE/"public.json"),
                    missing=ar.stamp(root/"missing.csv")))
    print("H71 INPUT",ar.stamp(out),flush=True)


def manifest(home,key):
    d=checked(home/FOLDER/"inventory.json",key)
    assert d["weights"]==WEIGHTS and len(d["book"])==4
    return d["book"]


def get(home,book,s,g,k):
    d=book[tag(s,g)]
    a=ar.load(path(home,s,g,k),d[k])["v"]
    n,t=len(d["locations"]),len(END[s])
    assert d["end"]==END[s].tolist()
    assert a.dtype==(np.float64 if k=="answer"else np.float32) and np.isfinite(a).all()
    assert a.shape==dict(pilot=(n,t,27),answer=(n,t,16),extra=(n,t,6,48),
                        history=(n,grid.prices("Cavity",g)["unique_history"]))[k]
    return a


if __name__=="__main__":
    home=Path(sys.argv[1])
    if len(sys.argv)==2:seal(home)
    else:stage(home,int(sys.argv[2]))
