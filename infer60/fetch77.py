"""Download only registered archives from public dataset revisions on shared storage."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import time,sys,os
from .registry import ar
from .fetch76 import read

ROOT="source77a"
PART=8*1024*1024
RAW={
"Drop":("FluidVerse/2D_SDBA_SSOO","7220f731837fdbc8c984a91c5fe29e70b4149d05",
        "256x256/ood_extrapolation_Mas_1.05_3.35_sd_1_2_3_4_5_We_20_to_60_20k_to_60k/test.h5",
        3442879137,"fb1eab02ef9f31a2f766b62e37f9e4c4927189172dff01425a388c104e54f9c9"),
"Vortex":("OneScience-Group/Kolmogorov_flow_2d","edfe0f8af7774c4f4c74357f0d85c71ad9ac2810",
        "kf_2d_re1000_256_120seed.npy",10066329728,
        "8eff8260ad2fbcd26c17461b2e2d1f1681e05ef7dc70ef9779142269ed814ca5")}


def file(home,p,i=0):
    assert i==0 and p in RAW
    return home/ROOT/(p+(".h5"if p=="Drop"else".npy"))


def sources():
    for p,(name,rev,origin,size,sha)in RAW.items():
        yield p,dict(name=name,rev=rev,origin=origin,sha=sha,start=0,count=size,size=size)


def one(home,p,i,v,part):
    f=file(home,p,i)
    f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists():return
    tmp=f.with_suffix(f.suffix+f".part{part}")
    a=part*PART
    b=min(v["count"],a+PART)
    if tmp.exists():
        assert tmp.stat().st_size==b-a
        return
    data=read(v,a,b)
    ar.write(tmp,data)


def assemble(home,p,i,v):
    path=file(home,p,i)
    if not path.exists():
        temp=path.with_suffix(path.suffix+".assembling")
        with open(temp,"wb")as f:
            for part in range((v["count"]+PART-1)//PART):
                q=path.with_suffix(path.suffix+f".part{part}")
                f.write(q.read_bytes())
        assert temp.stat().st_size==v["count"]and ar.stamp(temp)==v["sha"]
        os.replace(temp,path)
        for part in range((v["count"]+PART-1)//PART):
            path.with_suffix(path.suffix+f".part{part}").unlink()
    assert path.stat().st_size==v["count"]and ar.stamp(path)==v["sha"]


def run(home,idx):
    start=time.time()
    queue=[(home,p,0,v,j)for p,v in sources()for j in range((v["size"]+PART-1)//PART)
           if j%2==idx]
    bad=[]
    with ThreadPoolExecutor(6)as pool:
        jobs={pool.submit(one,*e):e for e in queue}
        for n,f in enumerate(as_completed(jobs),1):
            try:f.result()
            except Exception as e:
                b=jobs[f]
                bad.append((b[1],b[-1]))
                print("failed",b[1],b[-1],type(e).__name__,flush=True)
            if n%20==0:print("complete",idx,n,len(queue),round(time.time()-start,1),len(bad),flush=True)
    assert not bad,bad[:8]
    print("end",idx,flush=True)


def finish(home):
    import h5py
    import numpy as np
    for p,v in sources():
        assemble(home,p,0,v)
        print("verified",p,v["sha"],flush=True)
    z=np.load(file(home,"Vortex"),mmap_mode="r",allow_pickle=False)
    assert z.shape==(120,320,256,256)and z.dtype==np.float32
    with h5py.File(file(home,"Drop"),"r")as f:
        print("schema",len(f),list(f)[:5],flush=True)
        def describe(k):
            x=f[k]
            if hasattr(x,"shape"):print(k,x.shape,x.dtype.str)
            else:print("group",k,len(x),list(x)[:6])
        for k in list(f)[:3]:
            describe(k)
            if not hasattr(f[k],"shape"):
                for j in list(f[k])[:6]:describe(k+"/"+j)
    path=home/ROOT/"manifest.json"
    ar.put(path,dict(sources=dict(sources())))
    print("manifest",ar.stamp(path),flush=True)


if __name__=="__main__":
    idx,path=sys.argv[1:]
    if idx=="collect":finish(Path(path))
    else:run(Path(path),int(idx))
