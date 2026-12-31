"""Reserve previously unused upstream training recordings for replication.
Label split here is by file. No model is trained on these records.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,re,os,time
from .fetch153 import TASK,REPO,REV,LABELS,PART,read
from .catalog165 import listall
from .registry import ar

ROOT="cache165a"


def jobs(home):
    catalog={v["rfilename"]:v for v in listall(home)}
    rows=[]
    for name,p in TASK.items():
        rel=p+"/"+p+"_train_data_128x128_100ic_50t.npy"
        d=catalog[rel]
        assert d["size"]==d["lfs"]["size"]==128+334233600*(1+(name in ("Gray","Viscous")))
        assert re.fullmatch("[0-9a-f]{64}",d["lfs"]["sha256"])
        rows.append((name,0,dict(origin=rel,rev=REV,name=REPO,sha=d["lfs"]["sha256"],size=d["size"],start=0)))
    assert len({d["sha"]for p,i,d in rows})==8
    return rows


def file(home,p,i=0):return home/ROOT/p/f"{i:03}.bin"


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
    selected=sorted(assigned[idx],key=lambda k:(k[2]["size"]))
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
