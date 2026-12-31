"""Pinned public releases for additional prospective evaluation on GPFS."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os,sys,time,re,requests
from .registry import ar
from .fetch76 import read

ROOT="cache110a"
PART=10*1024*1024
REPOS={
 "Forced":("jorge-mif/kolmogorov","b0abd327b7695bd6b006db296dda88bde96f391b",
           "kolmogorov_Re1000_64_256x256_200steps_fullres.npy"),
 "Bump":("ayz2/hamiltonian_pdes","688d60989efec21d5327d851887be8b617800dfb",
          "SWE_Gaussian_valid_64.h5"),
 "Actuated":("Tejas-Anvekar/Viscous_Cahn_Hilliard_2D_Spatio-Temporal",
             "9cace70346ba3da36b56545b7c6f4c383b603fc2","train_0000.parquet"),
 "Shock":("ComplexMultiphaseFlows/SIDA","dad8d227c3fdfc35947b51b2a3e6fdeb09a5ccbb","OOD.h5"),
 "Interface":("polymathic-ai/rayleigh_taylor_instability","75166ae3304f95747519ce35c2e03c0c295a2691",
              "data/test/")}


def catalog(home,p):
    name,rev,path=REPOS[p]
    for folder in ("research110a","research80"):
        src=home/folder/(name.split("/")[-1]+".json")
        if src.exists():
            d=ar.get(src)
            break
    else:
        response=requests.get("https://huggingface.co/api/datasets/"+name+
                              "/revision/"+rev+"?blobs=true",timeout=45)
        response.raise_for_status()
        d=response.json()
    assert (d["sha"],d["id"])==(rev,name)
    files=[]
    for row in d["siblings"]:
        k=row["rfilename"]
        if not (k.startswith(path)if path.endswith("/")else k==path):continue
        assert ".." not in k and k.endswith((".parquet",".hdf5",".npy",".h5"))
        sha=row["lfs"]["sha256"]
        assert re.fullmatch("[a-f0-9]{64}",sha) and row["lfs"]["size"]==row["size"]
        files.append(dict(name=name,rev=rev,origin=k,size=row["size"],sha=sha,start=0,count=row["size"]))
    assert len(files)==(5 if p=="Interface"else 1)
    return sorted(files,key=lambda a:a["origin"])


def file(home,p,i):return home/ROOT/p/f"{i:03}.bin"


def jobs(home):
    entries=[(p,i,v) for p in REPOS for i,v in enumerate(catalog(home,p))]
    assert len(entries)==9==len(set(v["sha"] for _,_,v in entries))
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
