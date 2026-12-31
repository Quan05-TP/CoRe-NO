"""Acquire complete pinned HDF5 releases. No reading numerical arrays here."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os,sys,time,re
import requests
from .registry import ar
from .fetch76 import read

ROOT="cache80a"
PART=10*1024*1024
REPOS={
"Phase":("sada-group/cahn-hilliard","bc533c345020dc1800c5004c7142b0339d568212",57),
"Jets":("sada-group/barotropic-jets","ee743f7c73ede07afe0b2772a3ddd32d8872aa48",96),
"Caps":("sada-group/shock-caps","8385068d8d83c8f730d83d41c0a4600f82caef5f",50),
"Air":("FluidVerse/2D_SRBA_OOOO","2d31810d83b90d3081d7a0d0ca45636cda07aec8",1),
"Cooling":("polymathic-ai/turbulent_radiative_layer_3D","26fe3aa1ce19d374f1f83f1346650d0efba5046d",9),
"Dry":("sada-group/dry-atmosphere-3D","2548c3fca455d2fb4614668fdcad5ff34478629f",16),
}


def catalog(home,p):
    name,rev,count=REPOS[p]
    src=home/"research80"/(name.split("/")[-1]+".json")
    if src.exists():
        d=ar.get(src)
    else:
        resp=requests.get("https://hf-mirror.com/api/datasets/"+name+"/revision/"+rev+
                          "?blobs=true",timeout=30)
        resp.raise_for_status()
        d=resp.json()
    assert (d["sha"],d["id"])==(rev,name)
    files=[]
    for row in d["siblings"]:
        k=row["rfilename"]
        if not(k=="256x256/test.h5"if p=="Air"else k.startswith("data/test/")):continue
        assert ".."not in k and k.endswith((".h5",".hdf5"))
        sha=row["lfs"]["sha256"]
        assert re.fullmatch("[a-f0-9]{64}",sha) and row["lfs"]["size"]==row["size"]
        files.append(dict(name=name,rev=rev,origin=k,size=row["size"],sha=sha,start=0,count=row["size"]))
    assert len(files)==count
    return sorted(files,key=lambda v:v["origin"])


def file(home,p,i):
    return home/ROOT/p/f"{i:03}.h5"


def jobs(home):
    entries=[(p,i,v)for p in REPOS for i,v in enumerate(catalog(home,p))]
    assert len(entries)==229==len(set(v["sha"]for _,_,v in entries))
    return entries


def fetch(home,idx,threads=5):
    start=time.time()
    (home/ROOT).mkdir(exist_ok=True)
    full=jobs(home)
    if idx==0:ar.put(home/ROOT/"sources.json",dict(entries=full))
    assigned=[[],[]]
    size=[0,0]
    for p,i,v in sorted(full,key=lambda x:-x[2]["size"]):
        rank=int(size[1]<size[0])
        size[rank]+=v["size"]
        assigned[rank].append((p,i,v))
    # First get one header-bearing complete file per dataset. Mix sizes.
    selected=sorted(assigned[idx],key=lambda k:(k[1],k[2]["size"]))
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
                    if n%100==0:print("pieces",p,i,n,len(fut),round(time.time()-start),flush=True)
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
