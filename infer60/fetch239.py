"""H239. Public test files, verified on cluster before use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,time,os,re
from . import release170 as c
from .fetch153 import read,PART
from .registry import ar

ROOT="cache239a"
SOURCES=(("90879c/PhysBiasBench","e5c7e2ea1bcb9b763bbe59a771e95240935d3d4c"),
         ("abelsr1710/navier-stokes-2d-fno","42e044675bced9c4a38c5dad5ac5f255614db316"))
IC=("OOD-simple","simple","medium","complex","OOD-complex")
TASK=dict(Wave="wave",Two="gray_scott",Heat="fisher_kpp",Transport="burgers",Vortex="decay",
          Driven="kolmogorov",Pattern="swift_hohenberg",Chaotic="kuramoto_sivashinsky")
WIDE=("Wave","Two","Transport")


def jobs(home):
    out=[]
    for j,(name,rev)in enumerate(SOURCES):
        base="discovery239_"+name.split("/")[1]+".json"
        f=home/c.ROOT/base
        if not f.exists():c.public(home,"/api/datasets/"+name+"/revision/"+rev+"?blobs=true",base)
        d=ar.get(f)
        assert d["id"]==name and d["sha"]==rev
        index={s["rfilename"]:s for s in d["siblings"]}
        pairs=[(p,i,"Data/"+z+"/test/IC-"+t+".npy")for p,z in TASK.items()for i,t in enumerate(IC)]if not j else [("Forced",0,"data/train-00000-of-00001.parquet")]
        for p,i,k in pairs:
            v=index[k]
            assert v["size"]==v["lfs"]["size"] and re.fullmatch(r"[a-f0-9]{64}",v["lfs"]["sha256"])
            out.append((p,i,dict(name="datasets/"+name,origin=k,rev=rev,size=v["size"],sha=v["lfs"]["sha256"],start=0)))
    assert len(out)==41
    return out


def file(home,p,i):
    return home/ROOT/p/(f"{i:02}.parquet"if p=="Forced"else f"{i:02}.npy")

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
    selected=sorted(assigned[idx],key=lambda k:(k[0]!="Forced",k[1],k[0]))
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
            done+=v["size"]
            print("verified",p,i,done,size[idx],round(time.time()-start,2),flush=True)
    assert not bad,bad
    print("end",idx,flush=True)


if __name__=="__main__":
    idx,path,*args=sys.argv[1:]
    fetch(Path(path),int(idx),*map(int,args))
