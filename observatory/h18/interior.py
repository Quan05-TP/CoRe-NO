"""Independent diagnostic fields. Generate only on the external curator.

This command has access to answers. The sole printed quantities are
inventory status and cryptographic file digests. No scoring, visualizing,
model fitting or model selection takes place here.
"""
import sys,json
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from ..h15.ranges import read,request,sha,npfile,write
from ..h16 import dedalus
from ..h17 import depth_archive
from . import cohort,volume,smoke
from ident import panels

def volumes(root,q):
    stack=[]
    for e,t,o,n,h,v in q["frames"][-7:]:
        d=read(root/"volume"/"compressed"/f"{e}-{t}.npz")
        if str(d["body"])!=h or str(d["temp"])!=v:raise ValueError("snapshot")
        stack.append(d["x"])
    return np.stack(stack,1)

def forcing(root,q):
    names=cohort.doc(root/"forced/index/dedalus.json")
    i=int(q["source"].split("-")[1])
    frames=[]
    for j,(m,t,d,tag,pin)in enumerate(dedalus.readpart(names,"train",i,True)):
        grid=d["buoyancy_trajectory"]
        if pin!=q["archive"] or sha(grid[27:29].tobytes())!=q["response_frames"][j]:
            raise ValueError("forcing trajectory")
        if sha(m.tobytes())!=q["drivers"][j]:raise ValueError("driver")
        frames.append(dedalus.project(grid[22:29],d["spatial_coordinates"]))
    return np.stack(frames)

def plumes(q):
    b=request(smoke.url(q["archive"]),5384+smoke.FRAME*(q["episode"]*56+smoke.CUT-4),
              7*smoke.FRAME,smoke.TOTAL)[0]
    if sha(b)!=q["hashes"][-1][-1]:raise ValueError("density")
    return panels.coarsen(np.frombuffer(b,"<f8").reshape(7,128,128)).astype("f4")[None]


def sample(root,group,key,q,n):
    dest=root/"distance"/group/(key+".npz")
    if not dest.exists():
        if group=="materials":a=panels.coarsen(depth_archive.pressure(q)).astype("f4")[None]
        elif group=="forced":a=forcing(root,q)
        elif group=="volume":a=volumes(root,q)
        elif group=="smoke":a=plumes(q)
        else:raise KeyError(group)
        if a.shape!=(n,7,20,20)or not np.isfinite(a).all():raise ValueError("shape")
        # Keep the six consecutive increments. Report the original five
        # training intervals, plus the missing intermediate for lag checks.
        v=np.diff(a[:,:,5:15,5:15],axis=1)
        npfile(dest,delta=v)
    d=read(dest)["delta"]
    ref=root/group/"reference"/(key+".npz")
    if sha(ref.read_bytes())!=q["response"]:raise ValueError("target hash")
    if not np.array_equal(d[:,-1,3:7,3:7].reshape(n,16),read(ref)["y"].reshape(n,16)):
        raise ValueError("temporal offset")
    return sha(dest.read_bytes())

def pack(root,group,workers):
    index=root/"cohort.json"
    entries=cohort.doc(index)["entries"]
    jobs={}
    with ThreadPoolExecutor(workers)as pool:
        for label,t in entries.items():
            k,name=label.split("/",1)
            if k==group:jobs[pool.submit(sample,root,k,name,t["record"],t["n"])]=label
        if not jobs:raise ValueError("no cases")
        results={}
        for i,f in enumerate(as_completed(jobs)):
            results[jobs[f]]=f.result()
            if i%32==0:print(group,i+1,len(jobs),flush=True)
        path=root/"distance"/(group+".json")
        write(path,dict(files=results,identity=sha(index.read_bytes())))
        print(group,len(results),sha(path.read_bytes()))
if __name__=="__main__":pack(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
