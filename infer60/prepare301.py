"""H301. Independent target custody. Expose sensor values to inference only."""
from pathlib import Path
import sys,time,h5py,numpy as np
from . import geometry299 as g,system300 as m
from .registry import ar,save,table
from .report69 import archive
STAGE="observe301a"
PARTS=g.PANELS
N=1500


def run(root,home,k):
    spec=g.p.TASK[k]
    src=home/g.p.STAGE
    f=src/spec[0]
    meta=ar.get(src/(k+".json"))
    assert meta["md"]==spec[2] and ar.stamp(f)==meta["sha"]
    xy=g.coords(home,k)
    audit=g.audit(home,k)
    assert audit["design"]==m.FROZEN[k]
    h,j,y=g.select(xy,k)
    signal=[]
    late=[]
    truth=[]
    refs=[]
    with h5py.File(f,"r")as z:
        assert np.array_equal(z["x"][0,0],xy)
        assert z["u"].shape==(N,21,len(xy),1)
        for start in range(0,N,25):
            x=z["u"][start:start+25,:15,:,0]
            assert x.dtype==np.float32 and np.isfinite(x).all()
            refs.extend(ar.sha(r.tobytes())for r in x[:,0])
            H=np.concatenate([x[:,0,h[:36]],x[:,1:11,h].reshape(len(x),-1)],1)
            # Each packet is independent. The request index is never sent.
            q=np.stack([np.c_[x[:,t-2,j[:9]],x[:,t-1,j],x[:,t,j]]for t in (13,14)],1)
            target=np.diff(x[:,12:15,y].astype(float),axis=1)
            assert H.shape==(len(x),3916)and q.shape==(len(x),2,75)and target.shape==(len(x),2,16)
            signal.append(H)
            late.append(q)
            truth.append(target)
    e,l,t=map(np.concatenate,(signal,late,truth))
    unq=len(set(refs))
    groups={r:i for i,r in enumerate(sorted(set(refs)))}
    index=np.array([groups[u]for u in refs],dtype=np.int64)
    obs=save(root/"exterior"/(k+".npz"),h=e,q=l)
    out=save(root/"vault"/(k+".npz"),y=t,group=index)
    ar.put(root/(k+".json"),dict(geometry=audit,input=meta,exterior=obs,vault=out,n=len(e),unique=unq,
            paired_inputs=np.unique(e,axis=0).shape[0],design=m.FROZEN[k]))
    print("end",k,len(e),unq,obs,flush=True)


def seal(root,home):
    out={}
    for k in PARTS:
        info=ar.get(root/(k+".json"))
        for label in ("exterior","vault"):
            assert ar.stamp(root/label/(k+".npz"))==info[label]
        assert info["n"]==N
        out[k]=info
        print(k,info["unique"],info["paired_inputs"])
    ar.put(root/"inventory.json",out)
    print("locked",ar.stamp(root/"inventory.json"))
    archive(home,root,["inventory.json"],"pack301_")


if __name__=="__main__":
    r,h,i=sys.argv[1:]
    assert r==STAGE
    if i=="summary":seal(Path(r),Path(h))
    else:run(Path(r),Path(h),PARTS[int(i)])
