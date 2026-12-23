"""Curator-only recovery of the five signed fields from previously pinned byte ranges.

Do not supply these data to the training, nomination or inference environment.
"""
import sys,json,concurrent.futures as cf
from pathlib import Path
import numpy as np
from . import confined,cohort
from ..h15 import acoustic
from ..h15.ranges import sha,write,request,npfile
from ident import panels

def pressure(q):
    offset=50331648+(q["episode"]*q["frames"]+46)*acoustic.BLOCK
    b=request(q["url"],offset,7*acoustic.BLOCK,q["total"])[0]
    if sha(b)!=q["hashes"]["46"]:raise ValueError("changed pressure bytes")
    return np.frombuffer(b,"<f4").reshape(7,256,256)

def thermal(q,meta):
    a=[]
    for k,ref in q["frames"][-7:]:
        field,_,pin=confined.record(meta,k)
        if pin!=ref:raise ValueError("changed thermal bytes")
        a.append(field)
    return np.stack(a)

def save(folder,name,q,meta):
    f=folder/(name+".npz")
    seal=folder/(name+".json")
    if f.exists()and seal.exists()and sha(f.read_bytes())==cohort.doc(seal)["sha"]:return
    z=pressure(q)if "group"in q else thermal(q,meta[q["name"]])
    if z.shape!=(7,256,256)or not np.isfinite(z).all():raise ValueError("invalid native")
    grid=panels.coarsen(z)[:,5:15,5:15].astype("f4")
    h=np.diff(grid,axis=0)[[0,2,3,4,5]]
    if not np.isfinite(h).all():raise ValueError("nonfinite")
    npfile(f,h=h)
    write(seal,dict(sha=sha(f.read_bytes())))

def pack(root,part,workers):
    m=cohort.doc(root/"cohort.json")
    meta={name:cohort.doc(root/"confined"/"index"/(name+".json"))for name in confined.inventory(root)}
    if part not in ("pressure","thermal"):raise ValueError("partition")
    folder=root/"distance"/part
    folder.mkdir(parents=True,exist_ok=True)
    rows={name:q for name,q in m["entries"].items()if ("group"in q)==(part=="pressure")}
    if len(rows)!=(600 if part=="pressure"else 484):raise ValueError("count")
    errors=[]
    with cf.ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(save,folder,n,q,meta):n for n,q in rows.items()}
        for i,j in enumerate(cf.as_completed(jobs)):
            try:j.result()
            except Exception as e:
                print(jobs[j],str(e)[:128],flush=True)
                errors.append(jobs[j])
            if (i+1)%25==0:print(part,i+1,len(rows),len(errors),flush=True)
    if errors:raise ValueError(("retry",len(errors)))
    doc={k:cohort.doc(folder/(k+".json"))["sha"]for k in rows}
    f=root/"distance"/(part+".json")
    write(f,dict(files=doc,cohort=sha((root/"cohort.json").read_bytes())))
    print(part,sha(f.read_bytes()),flush=True)
if __name__=="__main__":pack(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
