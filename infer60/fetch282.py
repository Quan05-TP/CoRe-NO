"""H282. Public test files, verified on cluster before use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,time,os,re
from . import release170 as c
from .fetch153 import read,PART
from .registry import ar

ROOT="cache282a"
TASK={"Pulse":("sogeeking/wave","758c061b711fdc49f585ebb8d31082c20719a96b","test.h5",1179774224,
        "44b0746de56fcff3860677a580c17d242e6748d47d63256128cb34af760405c8"),
      "Remote":("sogeeking/wave_ood","6f7241270d6ffbc489769419e9b32f0843f560f2","val.h5",117982064,
        "d35fb378b897061748db560098151e67612633cb0a7b7ea6bc6605b6a5578b25")}


def jobs(home):
    return [(k,0,dict(name="datasets/"+source,origin=f,rev=rev,size=n,sha=sha,start=0))
           for k,(source,rev,f,n,sha)in TASK.items()]


def file(home,p,i=0):return home/ROOT/p/"source.h5"


def fetch(home,idx,threads=5):
    start=time.time()
    (home/ROOT).mkdir(exist_ok=True)
    full=jobs(home)
    if idx==0:
        p=home/ROOT/"sources.json"
        if p.exists():assert ar.get(p)==dict(entries=[list(row)for row in full])
        else:ar.put(p,dict(entries=full))
    assigned=[[],[]]
    size=[0,0]
    for p,i,v in sorted(full,key=lambda x:-x[2]["size"]):
        rank=int(size[1]<size[0])
        size[rank]+=v["size"]
        assigned[rank].append((p,i,v))
    # Prefer the smaller files on each node.
    selected=sorted(assigned[idx],key=lambda k:(k[0]!="Pulse",k[1],k[0]))
    print("assigned",idx,len(selected),size,flush=True)
    bad=[]
    done=0
    with ThreadPoolExecutor(threads)as pool:
        for p,i,v in selected:
            dst=file(home,p,i)
            dst.parent.mkdir(exist_ok=True)
            if not dst.exists():
                def piece(a):
                    tmp=dst.with_suffix(f".part{a}")
                    b=min(a+PART,v["size"])
                    if not tmp.exists():ar.write(tmp,read(v,a,b))
                    assert tmp.stat().st_size==b-a
                    return tmp
                offsets=list(range(0,v["size"],PART))
                fut=[pool.submit(piece,a)for a in offsets]
                failed=False
                for n,k in enumerate(as_completed(fut),1):
                    if k.exception():
                        print("error",p,i,type(k.exception()).__name__,flush=True)
                        failed=True
                    if n%20==0:print("pieces",p,i,n,len(fut),round(time.time()-start),flush=True)
                if failed:
                    bad.append([p,i])
                    continue
                merged=dst.with_suffix(".merge")
                with open(merged,"wb")as w:
                    for k in fut:w.write(k.result().read_bytes())
                assert merged.stat().st_size==v["size"]and ar.stamp(merged)==v["sha"]
                os.replace(merged,dst)
                for k in fut:k.result().unlink()
            else:assert dst.stat().st_size==v["size"]and ar.stamp(dst)==v["sha"]
            import h5py
            with h5py.File(dst,"r")as f:
                def info(name,x):
                    if isinstance(x,h5py.Dataset):print("dataset",name,x.shape,x.dtype,flush=True)
                print("top",p,len(f),list(f)[:4],flush=True)
                if len(f)<10:f.visititems(info)
                elif isinstance(f[list(f)[0]],h5py.Group):f[list(f)[0]].visititems(info)
            done+=v["size"]
            print("verified",p,i,done,size[idx],round(time.time()-start,2),flush=True)
    assert not bad,bad
    print("end",idx,flush=True)


if __name__=="__main__":
    idx,path,*args=sys.argv[1:]
    fetch(Path(path),int(idx),*map(int,args))
