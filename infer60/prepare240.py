"""H240. Exactly the H188 sensor geometry on the H239 reserved files.

Separate extraction from prediction. All panel metadata and target data
remain on shared storage. No interpolation, resampling across sites or
estimate of an unobserved frame is used in constructing the instrument.
"""
from pathlib import Path
import numpy as np,sys,torch,itertools,gc,time
from . import fetch239 as f,prepare188 as old,common146 as c,report150 as rep
from . import bases189 as shifted,bases191 as native
from .registry import ar,save,table,SLOTS
from .report69 import archive
ROOT="release240a"
TOP=tuple(f.TASK)
SOURCE=("Forced","Extra")
STRIDES=(1,2,3,4,5)
PANELS=tuple(k+str(t)for t in STRIDES for k in TOP)+SOURCE


def counts(k):
    return 200 if k=="Forced"else 1000 if k=="Extra"else 250


def parquet(path):
    import pyarrow.parquet as pq
    src=pq.ParquetFile(path)
    assert src.metadata.num_rows==1200
    rows=[]
    for b in src.iter_batches(batch_size=25,columns=["vorticity"]):
        col=b.column(0)
        assert not col.null_count and b.num_rows<=25
        for n in (64,64,20):
            q=col.flatten()
            assert len(q)==len(col)*n and not q.null_count
            col=q
        rows.append(col.to_numpy().reshape(-1,64,64,20).transpose(0,3,1,2).copy())
    data=np.concatenate(rows)
    assert data.shape==(1200,20,64,64)and np.isfinite(data).all()
    return data.astype(np.float32)


def extract(root,name,arr,refs,stride,ic):
    f0=root/"metadata"/(name+".json")
    if f0.exists():
        m=ar.get(f0)
        assert ar.stamp(root/"answer"/(name+".npz"))==m["answer"]
        assert ar.stamp(root/"instrument"/(name+".npz"))==m["history"]
        return
    h=[]
    q=[]
    y=[]
    tags=[]
    for i,v in enumerate(arr):
        assert len(v)==ic and v.shape[1:]in ((100,64,64),(20,64,64))
        sub=v[:,:15*stride:stride]
        assert sub.shape==(ic,15,64,64)and np.isfinite(sub).all()
        a,b,d=old.packet(sub,64)
        h.append(a)
        q.append(b)
        y.append(d)
        tags.extend(dict(file=i,row=j,initial=c.digest(w[0]).hex())for j,w in enumerate(sub))
    h,q,y=map(np.concatenate,(h,q,y))
    assert len(h)==counts(name)and h.dtype==q.dtype==np.float32 and y.dtype==np.float64
    assert old.short.verify(torch.as_tensor(h),14)
    x=save(root/"instrument"/(name+".npz"),h=h,q=q)
    answer=save(root/"answer"/(name+".npz"),z=y)
    ar.put(f0,dict(answer=answer,history=x,refs=refs,records=len(h),stride=stride,runs=tags,grid=64))
    print("extracted",name,len(h),stride,flush=True)


def run(root,home,i):
    jobs={(p,j):item for p,j,item in f.jobs(home)}
    def verified(p,j):
        v=jobs[p,j]
        path=f.file(home,p,j)
        assert path.stat().st_size==v["size"]and ar.stamp(path)==v["sha"]
        return path,v["sha"]
    if i==0:
        path,key=verified("Forced",0)
        z=parquet(path)
        extract(root,"Forced",[z[1000:]],[key],1,200)
        extract(root,"Extra",[z[:1000]],[key],1,1000)
        del z
        gc.collect()
    name=TOP[i]
    arrays=[]
    keys=[]
    for j in range(5):
        path,key=verified(name,j)
        v=np.load(path,allow_pickle=False,mmap_mode="r")
        assert v.shape==(50,100,1+int(name in f.WIDE),64,64) and v.dtype==np.float32
        arrays.append(v[:,:,0])
        keys.append(key)
    for s in STRIDES:extract(root,name+str(s),arrays,keys,s,50)
    print("end",i,flush=True)


def reference(home):
    for prefix,mod in (("170",old.prior),("175",old.old),("188",shifted),("188",native)):
        for k in mod.PARTS:
            h,q=mod.get(home,k,14,"cpu")
            tag=ar.get(home/mod.INPUT/"metadata"/(k+".json"))
            yield prefix+"_"+k,(*c.signature(h.numpy(),q.numpy()),set(r["initial"]for r in tag["runs"]))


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
        inv[k]=dict(record=ar.stamp(f0),history=item["history"],grid=64,n=n)
        for other,s2 in signatures.items():
            common=[len(v&b)for v,b in zip(sig,s2)]
            expected=int(other in PANELS and k not in SOURCE and other not in SOURCE and k[:-1]==other[:-1])
            repeats.append(dict(left=k,right=other,within=expected,history=common[0],query=common[1],both=common[2],first=common[3]))
        signatures[k]=sig
        census.append(dict(panel=k,n=n,stride=item["stride"],history=len(sig[0]),query=len(sig[1]),
                   both=len(sig[2]),first=len(sig[3])))
    table(root/"census.csv",census)
    table(root/"repeats.csv",repeats)
    ar.put(root/"inventory.json",inv)
    print("counts",len(census),sum(v["n"]for v in census),sum(2*v["n"]-v["both"]for v in census),flush=True)
    print("overlap",*[sum(r[k]for r in repeats if not r["within"])for k in ("history","query","both","first")],flush=True)
    print("locked",ar.stamp(root/"inventory.json"),flush=True)
    archive(home,root,["inventory.json","census.csv","repeats.csv"],"pack240_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==ROOT
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
