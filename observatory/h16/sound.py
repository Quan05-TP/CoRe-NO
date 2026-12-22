"""New pressure trajectories. Transfer and stress use disjoint files.

Select all observations that any registered reader may request. Do not
keep raw response frames. Validate clocks and startup hashes separately.
"""
import sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from ident import crossfield,panels
from observatory.h15 import acoustic
from observatory.h14 import acoustic as history
from observatory.h15.ranges import request,write,npfile,sha,read

def selection():
    used=history.exclusions()|set(history.plan()["groups"]["test"])
    used.update(r["group"] for a in (True,False)for r in acoustic.selection(a))
    result=[]
    for kind in ("inclusions","discontinuous"):
        start=16 if kind=="inclusions" else 0
        for k in range(start,start+4):
            name="Acoustic-train-acoustic_scattering_"+kind+f"_chunk_{k}"
            if any(q.startswith(name+"-")for q in used):raise ValueError("used file")
            for j in range(100):
                result.append(dict(j=j,k=k,kind=kind,group=name+f"-{j:03d}",
                                   url=acoustic.url(kind,k,"train")))
    return result

# Scalar lags include the common 16 and every position covered by the
# registered observations. Core labels remain inaccessible to training.
LAGS=(24,16,8,4,3,2,1,0)
def piece(root,r):
    key=r["group"]
    folder=root/"proof"/"sound"
    ledger=folder/(key+".json")
    source=root/"cache"/"sound"/(key+".npz")
    label=root/"reference"/"sound"/(key+".npz")
    if ledger.exists():
        meta=json.loads(ledger.read_bytes())
        for f,n in ((source,"input"),(label,"response")):
            if sha(f.read_bytes())!=meta[n]:raise ValueError(f)
        return
    raw={}
    y=[]
    x=[]
    start=acoustic.FIELDS[0][1]+r["j"]*102*acoustic.BLOCK
    for t,n in [(0,1),(26,1),(34,1),(42,1),(46,7)]:
        offset=start+t*acoustic.BLOCK
        data=request(r["url"],offset,n*acoustic.BLOCK,acoustic.TOTAL)[0]
        q=np.frombuffer(data,"<f4").reshape(-1,256,256)
        if not np.isfinite(q).all():raise ValueError("pressure")
        raw[t]=sha(data)
        if t==0:continue
        x.append(crossfield._exterior(q[:51-t]))
        if t==46:y=panels.coarsen(q[-2:])[:,8:12,8:12].astype("f4")
    a=np.concatenate(x)
    if a.shape!=(8,20,20) or a[:,5:15,5:15].any():raise ValueError("mask")
    npfile(source,x=a.astype("f4"),lags=np.array(LAGS))
    npfile(label,y=(y[1]-y[0]).reshape(16))
    write(ledger,dict(**r,raw=raw,initial=raw[0],input=sha(source.read_bytes()),
            response=sha(label.read_bytes())))

def download(root,workers=8,limit=800):
    selected=selection()
    urls=sorted(set(d["url"] for d in selected))
    # Complete numbered files for both geometries at the same rate.
    idx=sorted(range(len(selected)),key=lambda i:(i%100,i//100))
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(lambda url:acoustic.check_header(root/"sound",url),urls))
        jobs={pool.submit(piece,root,selected[k]):k for k in idx[:limit]}
        failed=[]
        for i,f in enumerate(as_completed(jobs)):
            try:f.result()
            except Exception as e:
                print("retry",jobs[f],type(e).__name__,str(e)[:90],flush=True)
                failed.append(jobs[f])
            if (i+1)%20==0:print("downloaded",i+1,len(failed),flush=True)
        if failed:raise ValueError(len(failed))

if __name__=="__main__":
    download(Path(sys.argv[1]),*map(int,sys.argv[2:]))
