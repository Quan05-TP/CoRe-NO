"""H275. Independent DyMixOp observations. Keep hidden labels on cluster.

Reference d53bec1217383ecaebde4095f7d7b31f9b4a733d. No score-dependent
selection of channel, time window, or instrument parameters.
"""
from pathlib import Path
import sys,numpy as np,torch,time,scipy.io as io,h5py
from . import fetch273 as f,prepare188 as old,prepare240 as release,bases241 as prev,common146 as c
from .registry import ar,table,save
from .report69 import archive
ROOT="release275a"
PANELS=tuple(f.TASK)
SOURCE=PANELS
START=(1000,1000,1230)
STRIDES=(1,)


def counts(k):
    assert k in PANELS
    return 200


def select(p,path):
    if p=="Riemann":
        with h5py.File(path,"r")as h:
            t=h["data"]
            assert t.shape==(1430,21,5,128,128)
            # Read only the predeclared sublattice and density channel.
            v=np.asarray(t[1230:,:15,0,::2,::2],dtype=np.float32)
    else:
        key="uv"if p=="Front"else "ws"
        a=io.loadmat(path,variable_names=[key],verify_compressed_data_integrity=True)[key]
        assert a.shape==((1200,21,2,64,64)if p=="Front"else(1200,20,1,64,64))
        v=a[1000:,:15,0].astype(np.float32)
    assert v.shape==(200,15,64,64)and np.isfinite(v).all()
    return np.ascontiguousarray(v)


def run(root,home,i):
    if i<len(PANELS):
        k=PANELS[i]
        info={k:v for k,j,v in f.jobs(home)}[k]
        path=f.file(home,k)
        for _ in range(1100):
            if path.is_file():break
            time.sleep(3.)
        assert path.stat().st_size==info["size"]and ar.stamp(path)==info["sha"]
        tag=root/"metadata"/f"{k}.json"
        if tag.exists():
            doc=ar.get(tag)
            assert ar.stamp(root/"answer"/f"{k}.npz")==doc["answer"]and doc["source"]==info
            assert ar.stamp(root/"instrument"/f"{k}.npz")==doc["history"]
        else:
            v=select(k,path)
            h,q,y=old.packet(v,64)
            assert old.short.verify(torch.as_tensor(h),14) and h.dtype==q.dtype==np.float32
            assert y.shape==(200,2,16)and y.dtype==np.float64
            runs=[dict(row=j,file=0,source_row=START[i]+j,initial=c.digest(a[0]).hex())for j,a in enumerate(v)]
            inputs=save(root/"instrument"/f"{k}.npz",h=h,q=q)
            hidden=save(root/"answer"/f"{k}.npz",z=y)
            ar.put(tag,dict(history=inputs,answer=hidden,records=200,grid=64,source=info,stride=1,runs=runs))
            print("verified",k,h.shape,q.shape,flush=True)
    print("end",i,flush=True)


def reference(home):
    yield from release.reference(home)
    for k in prev.PARTS:
        h,q=prev.get(home,k,14,"cpu")
        info=ar.get(home/prev.INPUT/"metadata"/(k+".json"))
        yield "240_"+k,(*c.signature(h.numpy(),q.numpy()),set(r["initial"]for r in info["runs"]))


def seal(root,home):
    inv={}
    census=[]
    signatures=dict(reference(home))
    repeats=[]
    for k in PANELS:
        f0=root/"metadata"/(k+".json")
        item=ar.get(f0)
        n=counts(k)
        assert ar.stamp(root/"answer"/(k+".npz"))==item["answer"]
        x=ar.load(root/"instrument"/(k+".npz"),item["history"])
        assert n==len(x["h"])==item["records"]==len(item["runs"])
        sig=(*c.signature(x["h"],x["q"]),set(v["initial"]for v in item["runs"]))
        inv[k]=dict(record=ar.stamp(f0),history=item["history"],grid=64,n=n,source=item["source"])
        for other,s2 in signatures.items():
            common=[len(v&b)for v,b in zip(sig,s2)]
            repeats.append(dict(left=k,right=other,history=common[0],query=common[1],both=common[2],first=common[3]))
        signatures[k]=sig
        census.append(dict(panel=k,n=n,stride=item["stride"],history=len(sig[0]),query=len(sig[1]),
                   both=len(sig[2]),first=len(sig[3])))
    table(root/"census.csv",census)
    table(root/"repeats.csv",repeats)
    ar.put(root/"inventory.json",inv)
    print("counts",census,flush=True)
    print("overlap",*[sum(r[k]for r in repeats)for k in ("history","query","both","first")],flush=True)
    print("locked",ar.stamp(root/"inventory.json"),flush=True)
    archive(home,root,["inventory.json","census.csv","repeats.csv"],"pack275_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==ROOT
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
