"""H187. Source integrity and restartable range requests on cluster only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,time,os,re,h5py
from . import release170 as c,fetch175 as base,catalog187
from .fetch153 import read,PART
from .registry import ar

ROOT="cache187a"
KEY="b33ecf6c013a60fc49e48278d585999e8cf7bbc1ece61284cc769a1085172592"
PANELS=base.PANELS
SPECTRA=("medium_grf","rough_grf","low_frequency_fourier")
REGIONS=base.REGIONS
NATIVE={"Flux":"Burgers_256.h5","Vortex":"NS_256.h5","Driven":"KolmFlow_valid_256.h5"}


def jobs(home):
    path=home/c.ROOT/"manifest_full.json"
    if not path.is_file():
        c.public(home,"/datasets/"+c.REPO+"/resolve/"+base.REV+"/release_manifest_full.json",path.name)
    assert ar.stamp(path)==KEY
    entries={v["path"]:v for v in ar.get(path)["files"]}
    out=[]
    for j,kind in enumerate(SPECTRA):
        for p,name in PANELS.items():
            for i,r in enumerate(REGIONS):
                rel=f"{name}/periodic/{kind}/{r}/shard_00003.h5"
                v=entries[rel]
                assert v["url"].endswith("data/"+rel) and re.fullmatch("[0-9a-f]{64}",v["sha256"])
                out.append((p,3*j+i,dict(name="datasets/"+c.REPO,origin="data/"+rel,rev=base.REV,
                            size=v["size"],sha=v["sha256"],start=0)))
    values={v["origin"]:v for v in catalog187.entries() if v["origin"].startswith("valid/")}
    for p,name in NATIVE.items():out.append((p,0,values["valid/"+name]))
    assert len(out)==len(set(v["sha"] for p,i,v in out))==39
    return out


def file(home,p,i):return home/ROOT/p/f"{i:02}.h5"


def catalog(home):
    for p,i,z in jobs(home):
        path=file(home,p,i)
        print(p,i,z["size"],path.exists(),flush=True)
        if path.exists():
            assert path.stat().st_size==z["size"] and ar.stamp(path)==z["sha"]
            with h5py.File(path,"r")as h:
                a=h["valid/u"] if p in NATIVE else h["trajectory"]
                print(p,i,a.shape,a.dtype,flush=True)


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
    selected=sorted(assigned[idx],key=lambda k:((k[1]//3 if k[0]in PANELS else 3),k[2]["size"]))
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
    if idx=="catalog":catalog(Path(path))
    else:fetch(Path(path),int(idx),*map(int,args))
