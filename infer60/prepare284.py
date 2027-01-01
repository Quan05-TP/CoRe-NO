"""H284. Independent ZEBRA observations. Keep hidden labels on cluster.

Reference b2ed874f6d948aaa256f2f97b7cc2f6509ad6c6f. No score-dependent
selection of channel, time window, or instrument parameters.
"""
from pathlib import Path
import sys,numpy as np,torch,time,scipy.io as io,h5py
from . import fetch282 as f,prepare188 as old,prepare240 as release,bases241 as prev,common146 as c
from .registry import ar,table,save
from .report69 import archive
ROOT="release284a"
PANELS=tuple(f.TASK)
SOURCE=PANELS
START=(0,0)
STRIDES=(1,)


def counts(k):
    assert k in PANELS
    return 1200 if k=='Pulse'else 120


def select(p,path):
    with h5py.File(path,"r")as h:
        f=h["train"]if "train" in h else h["test"]
        record=f["states"]
        assert record.shape==(counts(p),2,64,64,30)and record.dtype==np.float32
        z=np.asarray(record[:,0,:,:,:15]).transpose(0,3,1,2)
        seeds=np.asarray(f["seed"]).reshape(-1)
    assert z.shape==(counts(p),15,64,64)and np.isfinite(z).all()
    return np.ascontiguousarray(z),seeds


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
            v,seeds=select(k,path)
            h,q,y=old.packet(v,64)
            assert old.short.verify(torch.as_tensor(h),14) and h.dtype==q.dtype==np.float32
            assert y.shape==(counts(k),2,16)and y.dtype==np.float64
            runs=[dict(row=j,file=0,seed=int(seeds[j]),source_row=START[i]+j,initial=c.digest(a[0]).hex())for j,a in enumerate(v)]
            inputs=save(root/"instrument"/f"{k}.npz",h=h,q=q)
            hidden=save(root/"answer"/f"{k}.npz",z=y)
            ar.put(tag,dict(history=inputs,answer=hidden,records=counts(k),grid=64,source=info,stride=1,runs=runs))
            print("verified",k,h.shape,q.shape,flush=True)
    print("end",i,flush=True)


def reference(home):
    from . import prepare275,bases276
    yield from prepare275.reference(home)
    for k in bases276.PARTS:
        h,q=bases276.get(home,k,14,"cpu")
        info=ar.get(home/bases276.INPUT/"metadata"/(k+".json"))
        yield "275_"+k,(*c.signature(h.numpy(),q.numpy()),set(v["initial"]for v in info["runs"]))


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
                   both=len(sig[2]),first=len(sig[3]),seeds=len(set(v["seed"]for v in item["runs"]))))
    table(root/"census.csv",census)
    table(root/"repeats.csv",repeats)
    ar.put(root/"inventory.json",inv)
    print("counts",census,flush=True)
    print("overlap",*[sum(r[k]for r in repeats)for k in ("history","query","both","first")],flush=True)
    print("locked",ar.stamp(root/"inventory.json"),flush=True)
    archive(home,root,["inventory.json","census.csv","repeats.csv"],"pack284_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==ROOT
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
