"""Auxiliary seven-step readout of the same held trajectories.

Time offsets -8 to -2. The last required frame for these extra outcomes
is the final exterior frame of the main experiment. No new actuations or
optimization. All auxiliary labels are separately quarantined.
"""
import sys,json,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from ident import panels,crossfield
from . import pack,rbc,acoustic,holdout,protocol as P
from .ranges import request,sha,write,npfile,read
OFFSETS=np.arange(-8,-1)
LAST=40+OFFSETS
RECORDS=("Acoustic","MoreWave","RB","FreshRB","MoreRB")

def wave_labels(root,entry):
    path=root/"temporal"/"cache"/(entry["group"]+".npz")
    if path.exists():return
    off=acoustic.FIELDS[0][1]+(entry["episode"]*102+43)*acoustic.BLOCK
    stop=off+8*acoustic.BLOCK
    try:buf=request(entry["url"],off,stop-off,acoustic.TOTAL,tries=3)[0]
    except IOError:
        buf=b"".join(request(entry["url"],u,2*acoustic.BLOCK,acoustic.TOTAL,tries=9)[0]
                     for u in range(off,stop,2*acoustic.BLOCK))
    a=np.frombuffer(buf,"<f4").reshape(8,256,256)
    y=panels.coarsen(a)[:,8:12,8:12]
    npfile(path,y=np.diff(y.astype("f4"),axis=0).reshape(7,16),raw=sha(buf))

def download(root,workers):
    rows=acoustic.selection(False)+acoustic.selection(True)
    with ThreadPoolExecutor(max_workers=workers)as pool:
        futures=[pool.submit(wave_labels,root,row)for row in rows]
        failures=[]
        for i,f in enumerate(as_completed(futures)):
            try:f.result()
            except IOError as e:failures.append(str(e))
            if (i+1)%20==0:print(i+1,len(rows),len(failures),flush=True)
        if failures:raise IOError(failures[:3])
    print("WINDOWS READY",flush=True)

def extract(root,name):
    groups=json.loads((root/"audit"/(name+".json")).read_bytes())["group"]
    if name in RECORDS[:2]:
        raw=[]
        ys=[]
        xs=[]
        for group in groups:
            file=root/"temporal"/"cache"/(group+".npz")
            doc=read(file)
            raw.append(str(doc["raw"]))
            ys.append(doc["y"])
            views=[]
            for k in range(10,51,6):
                with np.load(root/"acoustic"/"parts"/group/f"0.{k}.npz")as f:
                    views.append(f["x"][:,0])
            xs.append(np.concatenate(views))
        return groups,np.stack(xs),np.stack(ys),raw
    part={"RB":"test","FreshRB":"train","MoreRB":"extra"}[name]
    xs=[]
    ys=[]
    raw=[]
    for ra in rbc.RA:
        folder=root/"rbc"/"frames"/part/str(ra)
        rows=[read(folder/f"{k}.npz")for k in range(1,42)]
        x=np.stack([crossfield._exterior(r["data"][:,1])for r in rows],1)
        y=np.stack([panels.coarsen(r["data"][:,1])[:,8:12,8:12]for r in rows[33:]],1)
        ys.append(np.diff(y.astype("f4"),axis=1).reshape(len(x),7,16))
        xs.append(x)
        raw.extend([str(r["sha"])for r in rows[33:]])
    return groups,np.concatenate(xs),np.concatenate(ys),raw

def curate(root):
    inputs={n:[]for n in P.PLANS}
    raw={}
    groups=[]
    ys=[]
    order=read(root/"curator"/"permutation.npz")["order"]
    for key in RECORDS:
        ids,x,y,origin=extract(root,key)
        if x.shape!=(len(ids),41,20,20)or x[:,:,5:15,5:15].any():raise ValueError("spatial mask")
        groups+=ids
        raw[key]=origin
        ys.append(y)
        for n in P.PLANS:
            u,v,t,c=pack.layout(n).T
            if c.any()or t.min()+LAST.min()<0 or t.max()>0:raise ValueError("unavailable")
            # Include the main observation time for exact cross-check only.
            a=x[:,np.r_[LAST,40][:,None]+t[None,:],u,v]
            inputs[n].append(a.astype("f4"))
    d=root/"temporal"
    ans=root/"answers"/"Windows.npz"
    npfile(ans,group=np.array(groups),y=np.concatenate(ys))
    write(root/"audit"/"Windows.json",dict(raw=raw,response=holdout.digest(ans),group=groups))
    pins={}
    for n,matrix in inputs.items():
        x=np.concatenate(matrix)[order]
        if not np.array_equal(x[:,-1],P.design(root,n)):raise ValueError("final offset")
        f=d/(n+".npz")
        npfile(f,x=x[:,:-1].reshape(-1,75))
        pins[n]=holdout.digest(f)
        if n==P.PLANS[0]:
            pilot=x[:,:-1,:16].reshape(-1,16)
            npfile(d/"pilot.npz",x=pilot)
            pins["pilot"]=holdout.digest(d/"pilot.npz")
        elif not np.array_equal(x[:,:-1,:16].reshape(-1,16),pilot):raise ValueError("pilot")
    write(d/"manifest.json",dict(queries=pins,response=holdout.digest(ans),
        audit=holdout.digest(root/"audit"/"Windows.json"),offsets=OFFSETS.tolist()))
    print("Temporal input",holdout.digest(d/"manifest.json"),flush=True)
if __name__=="__main__":
    d=Path(sys.argv[1])
    download(d,int(sys.argv[2]))
    curate(d)
