"""Independent acoustic archives, The Well by Polymathic AI, CC BY 4.0.

Two geometries, never use these files for training. The fixed maps contain
only archived exterior samples and masked test responses in curator storage.
"""
import argparse,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import h5py
from ident import panels,crossfield
from observatory.h14 import acoustic as history
from .ranges import sha,write,request,read,npfile
from pathway.external import _Header

BASE="https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_"
REVISIONS={"inclusions":"c17cd1d16fd351594ccea628e575650b404c4a91",
           "discontinuous":"1103c80a2975647674a07e08bcf5be0fe4c71ea1"}
FIELDS=[("t0_fields/pressure",50331648,1),("t1_fields/velocity",2759852032,2)]
TOTAL=8111783936
BLOCK=256*256*4

def url(kind,chunk,partition):
    return (BASE+kind+"/resolve/"+REVISIONS[kind]+"/data/"+
            partition+"/acoustic_scattering_"+kind+f"_chunk_{chunk}.hdf5")

def selection(supplement=False):
    used=history.exclusions() | set(history.plan()["groups"]["test"])
    valid=[]
    for kind,part,chunks in [("inclusions","train",(14,15)),("discontinuous","test",(18,19))]:
        for chunk in chunks:
            short=f"Acoustic-{part}-acoustic_scattering_{kind}_chunk_{chunk}"
            if any(g.startswith(short+"-") for g in used):
                raise ValueError("old trajectory")
            order=sorted(range(100),key=lambda i:sha(("h15-paired-v1/"+short+str(i)).encode()))
            ids=order[32:] if supplement else order[:32]
            for j in ids:
                valid.append(dict(group=short+f"-{j:03d}",family=kind,episode=j,
                                  url=url(kind,chunk,part),chunk=chunk,partition=part))
    if len(set(r["group"]for r in valid))!=(272 if supplement else 128):
        raise ValueError("count")
    return valid

def check_header(root,link):
    f=root/"headers"/(link.split("/")[-1]+".npz")
    if not f.exists():
        h=request(link,0,65536,TOTAL)[0]
        t=request(link,8388608,16384,TOTAL)[0]
        npfile(f,h=np.frombuffer(h,"u1"),t=np.frombuffer(t,"u1"))
    data=read(f)
    b=data["h"].tobytes().ljust(8388608,b"\0")+data["t"].tobytes()
    with h5py.File(_Header(b,TOTAL),"r") as h:
        for name,offset,n in FIELDS:
            a=h[name]
            if (a.shape!=(100,102,256,256)+((2,)if n==2 else ()) or
                    a.dtype.str!="<f4" or a.chunks or a.id.get_offset()!=offset):
                raise ValueError(link+" "+name)
        t=h["dimensions/time"][:]
        if not np.allclose(t,np.arange(102)*2/101,atol=1.e-6):
            raise ValueError("clock")
    return sha(b)

def pieces(i):
    # All scalar frames 10..50 and the two response frames. Only the
    # recent nine velocity frames are available in this experiment.
    yield 0,0,1
    for t in range(10,53,6):
        yield 0,t,min(6,53-t)
    for t in range(42,51,3):
        yield 1,t,3

def one(root,record,j,t,length):
    p=root/"parts"/record["group"]/f"{j}.{t}.npz"
    if p.exists():
        return
    _,offset,n=FIELDS[j]
    off=offset+(record["episode"]*102+t)*n*BLOCK
    size=length*n*BLOCK
    try:
        b=request(record["url"],off,size,TOTAL,tries=3)[0]
    except IOError:
        b=b"".join(request(record["url"],i,min(2*BLOCK,off+size-i),TOTAL)[0]
                   for i in range(off,off+size,2*BLOCK))
    a=np.frombuffer(b,"<f4").reshape(length,256,256,n)
    if not np.isfinite(a).all():raise ValueError("native frame")
    if t==0:
        # Initial condition hash is only for the curator.
        npfile(p,initial=sha(b),offset=off,size=size)
        return
    keep=min(length,51-t)
    ext=np.stack([crossfield._exterior(a[:keep,:,:,c]) for c in range(n)],1).astype("f4")
    if ext[:,:,5:15,5:15].any():
        raise ValueError("mask")
    label=panels.coarsen(a[keep:,:,:,0])[:,panels.CORE].astype("f4") if keep<length else np.zeros((0,100),"f4")
    npfile(p,x=ext,y=label,offset=off,size=size,raw=sha(b))

def main(root,workers,supplement=False,velocity=False):
    if velocity and not supplement:raise ValueError("velocity only is a supplement")
    plan=selection(supplement)
    if not velocity:write(root/("extra.json" if supplement else "plan.json"),plan)
    with ThreadPoolExecutor(workers)as pool:
        links=sorted(set(r["url"] for r in plan))
        digest=list(pool.map(lambda u:check_header(root,u),links))
        if not velocity:write(root/"headers.json",dict(zip(links,digest)))
        print("headers checked",flush=True)
        m=len(plan)//4
        order=[r for i in range(m) for r in plan[i::m]]
        jobs={(pool.submit(one,root,r,*piece)):(r["group"],piece)for r in order for piece in pieces(r)
              if not supplement or piece[0]==int(velocity)}
        failed=[]
        for i,f in enumerate(as_completed(jobs)):
            try:f.result()
            except Exception as e:
                print(jobs[f],type(e).__name__,str(e)[:80],flush=True)
                failed.append(jobs[f])
            if (i+1)%24==0:print("pieces",i+1,len(jobs),flush=True)
        if failed:raise ValueError(len(failed))
    print("Acoustic ready",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--supplement",action="store_true")
    parser.add_argument("--velocity",action="store_true")
    args=parser.parse_args()
    main(args.root,args.workers,args.supplement,args.velocity)
