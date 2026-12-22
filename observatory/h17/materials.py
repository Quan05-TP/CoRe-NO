"""Reserve untouched files for comparing learned propagation with earlier operators."""
import json,sys,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from observatory.h15 import acoustic,maze
from observatory.h16 import sound,cases
from observatory.h15.ranges import request,sha,read,write,npfile
from ident import crossfield,panels
from .confined import LAGS
def files():
    historical=sound.history.exclusions()|set(sound.history.plan()["groups"]["test"])
    history=historical|set(r["group"]for s in (True,False)for r in acoustic.selection(s))
    history.update(r["group"]for r in sound.selection())
    history.update(r[0]for r in maze.plan())
    rows=[]
    for kind,first in (("inclusions",20),("discontinuous",4),("maze",14)):
        for k in range(first,first+2):
            if kind=="maze":
                group="Maze-train-chunk_"+str(k)
                url=maze.M["prefix"]+"chunk_"+str(k)+".hdf5"
                m,total=202,maze.M["size"]
            else:
                group="Acoustic-train-acoustic_scattering_"+kind+f"_chunk_{k}"
                url=acoustic.url(kind,k,"train")
                m,total=102,acoustic.TOTAL
            if any(c.startswith(group+"-")for c in history):raise ValueError("historical file")
            for i in range(100):
                rows.append(dict(name=group+f"-{i:03d}",episode=i,archive=k,group=kind,
                    url=url,frames=m,total=total))
    return rows

def gather(root,q):
    folder=root/"materials"
    stem=q["name"]
    f=folder/"proof"/(stem+".json")
    if f.exists():return
    input_path=folder/"cache"/(stem+".npz")
    response_path=folder/"reference"/(stem+".npz")
    off=50331648+q["episode"]*q["frames"]*acoustic.BLOCK
    a=[]
    hashes={}
    for t,n in [(0,1),(26,1),(34,1),(42,1),(46,7)]:
        start=off+t*acoustic.BLOCK
        raw=request(q["url"],start,n*acoustic.BLOCK,q["total"])[0]
        z=np.frombuffer(raw,dtype="<f4").reshape(n,256,256)
        if not np.isfinite(z).all():raise ValueError("invalid pressure")
        hashes[t]=sha(raw)
        if t==0:continue
        a.append(crossfield._exterior(z[:51-t]))
        if t==46:y=panels.coarsen(z[-2:])[:,8:12,8:12].astype("f4")
    x=np.vstack(a).astype("f4")
    if x.shape!=(8,20,20)or x[:,5:15,5:15].any():raise ValueError("mask")
    npfile(input_path,x=x,lag=LAGS)
    npfile(response_path,y=(y[1]-y[0]).reshape(16))
    write(f,dict(**q,input=sha(input_path.read_bytes()),response=sha(response_path.read_bytes()),
                 initial=hashes[0],hashes=hashes))

def download(root,workers=4):
    rows=files()
    urls={q["url"]:q["group"]for q in rows}
    def check(entry):
        url,k=entry
        if k=="maze":return maze.header(url)
        return acoustic.check_header(root/"materials",url)
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(check,urls.items()))
        futures={pool.submit(gather,root,q):q["name"]for q in sorted(rows,key=lambda q:q["episode"])}
        errors=[]
        for i,fut in enumerate(as_completed(futures)):
            try:fut.result()
            except Exception as e:
                print("error",futures[fut],str(e)[:112],flush=True)
                errors.append(futures[fut])
            if (i+1)%25==0:print("material",i+1,len(errors),flush=True)
    if errors:raise ValueError("incomplete")
    print("MATERIALS COMPLETE",len(rows),flush=True)

if __name__=="__main__":download(Path(sys.argv[1]),*map(int,sys.argv[2:]))
