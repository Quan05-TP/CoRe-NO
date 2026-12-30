"""Extract time-disjoint exterior records with a permanent central hole.

HDF5 reads are restricted to ordinary numeric arrays. Never run downloaded
scripts. The experiment inventory stores hashes and counts only.
"""
import sys
from pathlib import Path
import numpy as np
import h5py
from . import fetch73 as raw,unpack73 as foil,grid68 as grid
from .registry import ar,save,table,checked
from .holdout70 import ROLES
from .slice69 import readat

ROOT="split73a"
GAPS=grid.GAPS
BLOCKS=4


def inputs(home,source):
    if source=="Guided":
        f=home/raw.ROOT/"chirp.mat"
        info=ar.get(f.with_name(f.name+".json"))
        assert info["md5"]==raw.FILES[f.name][2]and raw.digest(f)==info["sha256"]
        yield source,[(f,info["sha256"])]
    else:
        assert source in ("10um","5um")
        root=home/foil.FOLDER/source
        info=ar.get(root/"contents.json")
        files=info["files"]
        names=sorted({k.split("_")[1]for k in files})
        assert len(names)==(1 if source=="10um"else 3)
        for number in names:
            parts=[]
            for i in range(1,4):
                k=f"Thot_{number}_{i:02d}.mat"
                sha=files[k]["sha256"]
                assert raw.digest(root/k)==sha
                parts.append((root/k,sha))
            assert len(parts)==3
            yield "Foil"+source+"case"+number,parts
        assert len(files)==len(names)*3


def read(path,kind):
    name="Data"if kind=="Guided"else "Im_therm"
    if h5py.is_hdf5(path):
        with h5py.File(path,"r")as f:
            assert isinstance(f.get(name,getlink=True),h5py.HardLink)
            a=f[name]
            assert not a.is_virtual and not a.external
            assert a.ndim==3 and a.dtype.kind in "fiu"and a.size<2_100_000_000
            # MATLAB stores dimensions in reverse order in a raw HDF5 view.
            if kind=="Guided":v=a[...].transpose(0,2,1)
            else:v=a[:,4:620,49:460].transpose(0,2,1)
    else:
        from scipy.io import loadmat
        a=loadmat(path,variable_names=[name])[name]
        assert a.ndim==3 and a.dtype.kind in "fiu"
        if kind!="Guided":a=a[49:460,4:620]
        v=np.moveaxis(a,2,0)
    if kind=="Guided":
        assert len(v)==2048 and sorted(v.shape[1:])==[279,365],v.shape
    else:assert v.shape[1:]==(411,616)
    return np.asarray(v,dtype="f",order="C")


def centers(h,w):
    return tuple((h*i//4,w*j//4)for i in (1,2,3)for j in (1,2,3))


def capture(z,center,g):
    ends=np.arange(28,len(z),8)
    assert len(ends)>0
    pos=np.asarray([(*center,t)for t in ends])
    x=grid.layout("Cavity",g)
    k=grid.TARGET
    h=grid.source_book("Cavity",g)[0]
    def take(v):
        assert not (v<0).any()and (v<np.array([*z.shape[1:],len(z)])).all()
        return readat(z,v)
    a=take(h+np.array((*center,0)))
    assert h[:,2].max()<min(ends)+x[...,2].min()
    val=take(x[None]+pos[:,None,None])
    np.testing.assert_array_equal(np.repeat(val[:,:1,:27],6,axis=1),val[:,:,:27])
    target=take(k[None]+pos[:,None]).astype("d")
    with np.errstate(invalid="ignore"):y=target[:,16:]-target[:,:16]
    return dict(history=a,pilot=val[:,0,:27],extra=val[:,:,27:],answer=y)


def tag(name,s,g):return f"{name}_d{s}_g{g}"


def path(home,name,s,g,k):
    assert k in ROLES
    return home/ROOT/(tag(name,s,g)+"_"+k+".npz")


def stage(home,source):
    history={}
    missing=[]
    for name,parts in inputs(home,source):
        arr=[read(f,source)for f,_ in parts]
        field=arr[0] if len(arr)==1 else np.concatenate(arr)
        del arr
        size=len(field)//BLOCKS
        for s in (1,4 if source=="Guided"else 16):
            kept=[]
            local={g:[]for g in GAPS}
            for j in range(BLOCKS):
                record=field[j*size:(j+1)*size:s]
                for i,xy in enumerate(centers(*record.shape[1:])):
                    pair={g:capture(record,xy,g)for g in GAPS}
                    counts={(g,k):int((~np.isfinite(q)).sum())for g in GAPS for k,q in pair[g].items()}
                    valid=max(counts.values())==0
                    for (g,k),n in counts.items():
                        missing.append(dict(name=name,stride=s,gap=g,block=j,hole=i,role=k,
                                            invalid=n,kept=int(valid)))
                    if valid:
                        kept.append([j,i,*xy])
                        for g in GAPS:local[g].append(pair[g])
            assert len(kept)>0
            for g in GAPS:
                spec=dict(name=name,stride=s,gap=g,shape=list(field.shape),locations=kept,
                    hashes=[h for _,h in parts],windows=list(range(28,len(record),8)))
                for k in ROLES:
                    spec[k]=save(path(home,name,s,g,k),v=np.stack([v[k]for v in local[g]]))
                history[tag(name,s,g)]=spec
                print("complete",name,s,g,len(kept),len(spec["windows"]),flush=True)
        del field
    doc=home/ROOT/(source+".json")
    f=doc.with_suffix(".csv")
    table(f,missing)
    ar.put(doc,dict(book=history,missing=ar.stamp(f)))
    print("end",source,ar.stamp(doc),flush=True)


def get(home,book,name,s,g,k):
    d=book[tag(name,s,g)]
    assert (name,s,g)==(d["name"],d["stride"],d["gap"])
    v=ar.load(path(home,name,s,g,k),d[k])["v"]
    b,t=len(d["locations"]),len(d["windows"])
    dim={"history":(b,grid.prices("Cavity",g)["unique_history"]),
         "pilot":(b,t,27),"extra":(b,t,6,48),"answer":(b,t,16)}
    assert v.shape==dim[k]and v.dtype==np.dtype("d"if k=="answer"else "f")
    assert np.isfinite(v).all()
    return v


def combine(home,keys):
    names=("Guided","10um","5um")
    assert len(keys)==len(names)
    book={}
    for name,key in zip(names,keys):
        f=home/ROOT/(name+".json")
        rec=checked(f,key)
        assert rec["missing"]==ar.stamp(f.with_suffix(".csv"))
        assert not set(book)&set(rec["book"])
        book.update(rec["book"])
    assert len(book)==20
    for k,d in book.items():
        p,s,g=d["name"],d["stride"],d["gap"]
        assert k==tag(p,s,g)
        assert d["locations"]==book[tag(p,s,18-g)]["locations"]
        for role in ROLES:get(home,book,p,s,g,role)
    doc=home/ROOT/"seal.json"
    ar.put(doc,dict(roots=dict(zip(names,keys)),book=book))
    print("inventory",ar.stamp(doc),flush=True)


if __name__=="__main__":
    home=Path(sys.argv[1])
    if sys.argv[2]=="collect":combine(home,sys.argv[3:])
    else:stage(home,sys.argv[2])
