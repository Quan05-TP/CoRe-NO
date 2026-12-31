"""Small, checked subset of the CC BY PDE-OBS paper slice. Metadata only until scoring."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,time,os,re,h5py
from . import release170 as c
from .fetch153 import read,PART
from .registry import ar

REV="3429d734ee4601d0d76ef014c2bb799fbb72cd63"
KEY="a61f2d279b973a9226afde34c03dae98814cb6dfab897989769d620795acc56c"
ROOT="cache170a"
PANELS=dict(Heat="heat",Reaction="reaction_diffusion",Burgers="burgers",Navier="navier_stokes")
REGIONS=("low","medium","high")


def jobs(home):
    rev,m=c.manifest(home)
    assert rev==REV and ar.stamp(home/c.ROOT/"manifest.json")==KEY
    entries={x["path"]:x for x in m["files"]}
    rows=[]
    for p,k in PANELS.items():
        for i,r in enumerate(REGIONS):
            rel=k+"/periodic/smooth_grf/"+r+"/shard_00003.h5"
            z=entries[rel]
            assert z["url"].endswith("data/"+rel) and re.fullmatch("[a-f0-9]{64}",z["sha256"])
            rows.append((p,i,dict(name="datasets/"+c.REPO,origin="data/"+rel,
                    size=z["size"],sha=z["sha256"],rev=rev,start=0)))
    assert len({x["sha"]for p,i,x in rows})==12
    return rows


def file(home,p,i):return home/ROOT/p/f"{REGIONS[i]}.h5"


def catalog(home):
    for p,i,z in jobs(home):
        f=file(home,p,i)
        assert ar.stamp(f)==z["sha"]
        with h5py.File(f,"r")as d:
            if i==0: print(p,{k:(v.shape,str(v.dtype)[:48])for k,v in d.items()if hasattr(v,"shape")})
            print(p,i,len(d["trajectory"]))
            if p=="Heat" and i==0:
                for k in d.keys():
                    if "meta"in k:
                        try:
                            import json
                            x=json.loads(d[k][0])
                            print("record keys",sorted(x)[:45],{k:v for k,v in x.items()if k in
                                ("seed","record_index","sample_index","stored_times","regime")})
                        except Exception as e:print(type(e).__name__)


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
    if idx=="catalog":catalog(Path(path))
    else:fetch(Path(path),int(idx),*map(int,args))
