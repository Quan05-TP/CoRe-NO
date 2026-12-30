"""Post-score staging of the two released instruments for failure analysis."""
from pathlib import Path
import torch,sys,numpy as np,h5py
from . import score73 as score,measure73 as m
from .registry import ar,save
from reach53.budget import configure
KEYS={"Guided":"9f3b2be1687c8e0bae053bde42037476170333cd5bdb44a0820a1390ea8cb04d","10um":"28146b0883a7233f750d41780629280789ca060c9ca7f28b15ac53da166856b1"}
ROOT="inspect73a"
R=64


def grab(home,src,spec,quarter):
    # The previously committed records, not a second test-set selection.
    name=spec["name"]
    n=spec["shape"][0]//4
    pos=[]
    for k,sha in enumerate(spec["hashes"]):
        if src=="Guided":f=home/"records73a"/"chirp.mat"
        else:f=home/"foil73a"/src/f"Thot_06_{k+1:02d}.mat"
        stride=spec["shape"][0]//len(spec["hashes"])
        lo=max(quarter*n-k*stride,0)
        hi=min((quarter+1)*n-k*stride,stride)
        if lo>=hi:continue
        assert m.raw.digest(f)==sha
        with h5py.File(f,"r")as inp:
            field="Data" if src=="Guided" else "Im_therm"
            assert isinstance(inp.get(field,getlink=True),h5py.HardLink)
            d=inp[field]
            assert d.ndim==3 and d.dtype.kind=="f" and not d.is_virtual and not d.external
            if src=="Guided":a=d[lo:hi]
            else:a=d[lo:hi,4:620,49:460]
            pos.append(np.asarray(a.transpose(0,2,1),dtype="f",order="C"))
        print("part",src,k,lo,hi,flush=True)
    z=np.concatenate(pos)
    assert list(z.shape)==[n,*spec["shape"][1:]]
    return z


def verify(z,home,src,book,q):
    center=m.centers(*z.shape[1:])
    for row in book.values():
        name,s,g=row["name"],row["stride"],row["gap"]
        v=m.get(home,book,name,s,g,"answer")
        for idx,(block,i,u,w)in enumerate(row["locations"]):
            if block!=q:continue
            assert center[i]==(u,w)
            val=m.capture(z[::s],(u,w),g)
            np.testing.assert_array_equal(val["answer"],v[idx])
    return center


def setup(home,i):
    configure()
    src=list(KEYS)[i//4]
    q=i%4
    book,_,_=score.packs(home,src,KEYS[src])
    z=grab(home,src,next(iter(book.values())),q)
    centers=verify(z,home,src,book,q)
    a=torch.as_tensor(z,device="cuda")
    b=torch.stack([a[:,u-R:u+R,w-R:w+R]for u,w in centers])
    assert list(b.shape)==[9,len(a),2*R,2*R]
    path=home/ROOT
    count=int((~b.isfinite()).sum())
    sha=save(path/f"{i}.npz",v=b.cpu().numpy())
    ar.put(path/f"{i}.json",dict(slot=i,source=src,quarter=q,sha256=sha,forecasts=KEYS[src],bad=count))
    print("complete",src,q,count,sha,flush=True)
    print("end",i,flush=True)


def samples(home,i):
    doc=ar.get(home/ROOT/f"{i}.json")
    src=list(KEYS)[i//4]
    assert (doc["source"],doc["slot"],doc["quarter"],doc["forecasts"])==(src,i,i%4,KEYS[src])
    return src,torch.as_tensor(ar.load(home/ROOT/f"{i}.npz",doc["sha256"])["v"],device="cuda")


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    assert job==ROOT
    setup(Path(path),int(i))
