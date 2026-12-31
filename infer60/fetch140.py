"""Additional public sources for eligibility checks on GPFS."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os,sys,time,re,requests
from .registry import ar
from .fetch76 import read

ROOT="cache140a"
PART=10*1024*1024
PYFR=("empirischtech/pyfr-cylinder-kh","ab57aa97e68fcaa65c70b3dc84ed4d70a69632ec")
REPOS={
 "Wake":(*PYFR,"cylinder/holdout/"),
 "Layer":(*PYFR,"kh/holdout/"),
 "Ood":("sogeeking/vorticity_ood","81b5a69c018ea992be924e3b7d36cf7fb3b31e22","val.h5"),
 "Vort":("sogeeking/vorticity","8a20d9840fc7b53a70a84e0add8881b70ec578ec","test.h5")}

def catalog(home,p):
    name,rev,path=REPOS[p]
    src=home/("sources138"if p=="Ood"else"sources139")/(name.replace('/','_')+'.json')
    if src.exists():d=ar.get(src)
    else:
        r=requests.get('https://hf-mirror.com/api/datasets/'+name+'/revision/'+rev+'?blobs=true',timeout=40)
        r.raise_for_status()
        d=r.json()
    assert d['id']==name and d['sha']==rev
    out=[]
    for v in d['siblings']:
        file=v['rfilename']
        if file!=path and not(path.endswith("/")and file.startswith(path)and file.endswith(".npy")):continue
        assert v['lfs']['size']==v['size']and re.fullmatch('[0-9a-f]{64}',v['lfs']['sha256'])
        out.append(dict(name=name,rev=rev,origin=file,sha=v["lfs"]["sha256"],size=v["size"],start=0,count=v["size"]))
    assert len(out)==dict(Wake=30,Layer=10,Ood=1,Vort=1)[p]
    return sorted(out,key=lambda k:k["origin"])


def file(home,p,i):return home/ROOT/p/f"{i:03}.bin"


def jobs(home):
    entries=[(p,i,v) for p in REPOS for i,v in enumerate(catalog(home,p))]
    assert len(entries)==42==len(set(v["sha"] for _,_,v in entries))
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
    # Prefer the smaller files on each node.
    selected=sorted(assigned[idx],key=lambda k:(k[0]=="Interface",k[1],k[2]["size"]))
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
