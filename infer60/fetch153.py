"""Pinned APEBench-derived test recordings. Only test files, on shared storage."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import requests,sys,time,os,re
from .registry import ar

REPO="mamoeed/apebench-pde-simulation-data"
REV="ba614e7ff809f6a744514ba0faca6a9a3709bd87"
ROOT="cache153a"
PART=10*1024*1024
TASK={"Transport":"advection2D_hard","Mixed":"advdiff2D","Viscous":"burgers2D","High":"dypdiff2D",
      "Fisher":"fisher2D","Gray":"grayscott2D","Kolmogorov":"kolmflow2D","Chaotic":"kuramoto2D"}
LABELS=tuple(TASK)


def jobs(home):
    path=home/"sources153"/"apemodel.json"
    if path.exists():doc=ar.get(path)
    else:
        r=requests.get("https://hf-mirror.com/api/models/"+REPO+"/revision/"+REV+"?blobs=true",timeout=40)
        r.raise_for_status()
        doc=r.json()
    assert (doc["id"],doc["sha"])==(REPO,REV)
    files={v["rfilename"]:v for v in doc["siblings"] if "_test_"in v["rfilename"]}
    assert len(files)==8
    out=[]
    for p,label in TASK.items():
        f=label+"/"+label+"_test_data_128x128_30ic_200t.npy"
        v=files[f]
        assert re.fullmatch("[a-f0-9]{64}",v["lfs"]["sha256"])
        assert v["size"]==v["lfs"]["size"]==128+395182080*(1+(p in ("Viscous","Gray")))
        out.append((p,0,dict(origin=f,rev=REV,name=REPO,sha=v["lfs"]["sha256"],size=v["size"],start=0)))
    assert len({v["sha"]for _,i,v in out})==8
    return out


def file(home,p,i=0):return home/ROOT/p/f"{i:03}.bin"


def read(v,a,b):
    url="/"+v["name"]+"/resolve/"+v["rev"]+"/"+v["origin"]
    start=v["start"]
    for retry in range(8):
        try:
            host="hf-mirror.com"if retry<6 else "huggingface.co"
            headers={"Range":f"bytes={start+a}-{start+b-1}","Accept-Encoding":"identity"}
            with requests.get("https://"+host+url,stream=True,headers=headers,timeout=(9,55))as r:
                if r.status_code==429:
                    time.sleep(max(40.,float(r.headers.get("Retry-After","70"))))
                    continue
                assert r.url.startswith("https://")and r.status_code==206
                assert r.headers.get("Content-Range")==f"bytes {start+a}-{start+b-1}/{v['size']}"
                data=r.raw.read(b-a+1)
                assert len(data)==b-a
                return data
        except Exception as e:
            print("retry",v["origin"],a,retry,type(e).__name__,flush=True)
            if retry<7:time.sleep(1.5*retry+1)
    raise IOError((v["origin"],a,b))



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
