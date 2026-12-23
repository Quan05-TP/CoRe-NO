"""Curator's fresh stress cohort. Do not transfer response data to a GPU node."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys
from ..h15 import acoustic,maze
from ..h17 import materials
from ..h18 import pressure as previous
from ..h15.ranges import request,write,sha,npfile
from ident import panels
import numpy as np
from ..h16 import sound
STARTS=(("inclusions",24),("discontinuous",8),("maze",6))

def files():
    used=sound.history.exclusions()|set(sound.history.plan()["groups"]["test"])
    used.update(r["group"]for extra in (True,False)for r in acoustic.selection(extra))
    used.update(r["group"]for r in sound.selection())
    used.update(r["name"]for r in materials.files())
    used.update(r[0]for r in maze.plan())
    used.update(r["name"]for r in previous.files())
    out=[]
    for kind,first in STARTS:
        for k in range(first,first+2):
            if kind=="maze":
                if k in (1,2,12,13,14,15,16,17,18,19):raise ValueError("reserved maze")
                group="Maze-train-chunk_"+str(k)
                url=maze.M["prefix"]+"chunk_"+str(k)+".hdf5"
                steps,total=202,maze.M["size"]
            else:
                group="Acoustic-train-acoustic_scattering_"+kind+f"_chunk_{k}"
                url=acoustic.url(kind,k,"train")
                steps,total=102,acoustic.TOTAL
            if any(s.startswith(group+"-")for s in used):raise ValueError("historical file")
            for j in range(0,100,2):
                out.append(dict(name=group+f"-{j:03d}",episode=j,archive=k,group=kind,
                    url=url,frames=steps,total=total))
    return out

def gather(root,q):
    d=root/"materials"
    key=q["name"]
    p=d/"proof"/(key+".json")
    if p.exists():return
    f=d/"cache"/(key+".npz")
    g=d/"reference"/(key+".npz")
    start=50331648+q["episode"]*q["frames"]*acoustic.BLOCK
    hashes=[]
    # Acquire the same frames at all media, preserving the full
    # last seven for the interior transfer diagnostic.
    x=np.zeros((13,20,20),dtype="f4")
    for t,n in ((0,1),(38,1),(42,1),(46,7)):
        data=request(q["url"],start+t*acoustic.BLOCK,n*acoustic.BLOCK,q["total"])[0]
        hashes.append(sha(data))
        a=np.frombuffer(data,"<f4").reshape(n,256,256)
        if not np.isfinite(a).all():raise ValueError("field")
        if t:
            b=panels.coarsen(a).astype("f4")
            x[t-38:t-38+n]=b[:51-t]
    x[:,5:15,5:15]=0.
    npfile(f,x=x,lag=[12,8,4,3,2,1,0])
    npfile(g,delta=np.diff(b[:,5:15,5:15],axis=0))
    write(p,dict(**q,input=sha(f.read_bytes()),response=sha(g.read_bytes()),
                 initial=hashes[0],hashes=hashes))


def collect(root,workers):
    rows=files()
    urls={r["url"]:r["group"]for r in rows}
    def check(url):
        if urls[url]=="maze":return maze.header(url)
        return acoustic.check_header(root/"materials",url)
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(check,urls))
        pending={pool.submit(gather,root,v):v["name"]for v in sorted(rows,key=lambda q:q["episode"])}
        bad=[]
        for i,f in enumerate(as_completed(pending)):
            try:f.result()
            except Exception as e:
                print(pending[f],str(e)[:120],flush=True)
                bad.append(pending[f])
            if (i+1)%25==0:print(i+1,"of",len(rows),"bad",len(bad),flush=True)
        if bad:raise ValueError(("retry",len(bad)))
if __name__=="__main__":collect(Path(sys.argv[1]),int(sys.argv[2]))
