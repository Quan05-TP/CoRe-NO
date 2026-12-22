"""Independent topology shift on The Well maze chunks 12/13, pressure only.

No changes to the 673-case primary evaluation. This stress test does not
share any files with historical work. Pin header and time index. The range
reader uses the actual stored time spacing rather than the card formula.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json
import numpy as np,h5py
from pathlib import Path
from . import acoustic,pack,paired
from .ranges import request,sha,write,npfile,read
from observatory.h13.acoustic import META
from ident import crossfield,panels
M=META["maze"]
def plan():
    rows=[]
    for j in (12,13):
        prefix="Maze-train-chunk_"+str(j)
        link=M["prefix"]+"chunk_"+str(j)+".hdf5"
        assert j not in (1,2,16,17,18,19)
        order=sorted(range(100),key=lambda i:sha((prefix+f"-{i:03}-h15").encode()))
        for i in order[:48]:
            rows.append((prefix+f"-{i:03}",link,j,i))
    return rows
def header(link):
    h=request(link,0,65536,M["size"])[0]
    t=request(link,8388608,16384,M["size"])[0]
    if sha(h)!=M["header"]or sha(t)!=M["dimensions"]:raise ValueError("changed header")
    with h5py.File(acoustic._Header(h.ljust(8388608,b"\0")+t,M["size"]),"r")as g:
        field=g["t0_fields/pressure"]
        assert field.shape==(100,202,256,256)and field.id.get_offset()==50331648
        assert field.dtype.str=="<f4"and not field.chunks
        time=g["dimensions/time"][:]
        assert np.allclose(time,np.arange(202)*4/201)
    return list(map(float,time[10:53]))
def piece(root,row,k):
    group,url,j,i=row
    f=root/"maze"/group/f"{k}.npz"
    if f.exists():return
    t=10+6*k
    if k==-1:t=0
    length=1 if k==-1 else min(6,53-t)
    start=50331648+(202*i+t)*acoustic.BLOCK
    size=length*acoustic.BLOCK
    try:buf=request(url,start,size,M["size"],tries=4)[0]
    except IOError:
        buf=b"".join(request(url,p,min(524288,start+size-p),M["size"])[0]
                     for p in range(start,start+size,524288))
    a=np.frombuffer(buf,"<f4").reshape(length,256,256)
    if not np.isfinite(a).all():raise ValueError("nonfinite")
    if k==-1:
        npfile(f,initial=sha(buf))
        return
    n=min(51-t,length)
    x=crossfield._exterior(a[:n])[:,paired.SITES[:,0],paired.SITES[:,1]]
    y=panels.coarsen(a[n:])[:,8:12,8:12]if n<length else np.zeros((0,4,4))
    npfile(f,x=x.astype("f4"),y=y.astype("f4"),raw=sha(buf),start=start,size=size)
def download(root,workers=6):
    rows=plan()
    with ThreadPoolExecutor(workers)as pool:
        checks=list(pool.map(header,sorted(set(r[1]for r in rows))))
        if checks[0]!=checks[1]:raise ValueError("times")
        write(root/"maze"/"selection.json",dict(time=checks[0],groups=rows,revision=M["prefix"]))
        todo=[pool.submit(piece,root,r,k)for k in range(-1,8)for r in rows]
        for i,f in enumerate(as_completed(todo)):
            f.result()
            if (i+1)%24==0:print(i+1,len(todo),flush=True)
    print("MAZE READY",flush=True)
def curate(root):
    x=[];y=[];ids=[];starts=[];blocks=[];raw=[]
    for name,url,j,i in plan():
        folder=root/"maze"/name
        rows=[read(folder/f"{k}.npz") for k in range(8)]
        a=np.concatenate([r["x"]for r in rows])[40-np.array(paired.LAGS)]
        response=np.concatenate([r["y"]for r in rows])
        x.append(a)
        y.append((response[1]-response[0]).reshape(16))
        ids.append(name)
        blocks.append(j)
        starts.append(str(read(folder/"-1.npz")["initial"]))
        raw.append([str(r["raw"])for r in rows])
    if len(set(starts))!=96:raise ValueError("repeated pressure")
    for n in ("Acoustic","MoreWave"):
        if set(starts)&set(json.loads((root/"audit"/(n+".json")).read_bytes())["initial"]):
            raise ValueError("overlap")
    npfile(root/"wide"/"Maze.npz",x=np.stack(x),group=ids,block=blocks)
    f=root/"answers"/"Maze.npz"
    npfile(f,y=np.stack(y),group=ids)
    write(root/"audit"/"Maze.json",dict(initial=starts,group=ids,raw=raw,response=sha(f.read_bytes())))
    print("96 distinct maze starts")
if __name__=="__main__":
    root=Path(sys.argv[1])
    download(root,*map(int,sys.argv[2:]))
    curate(root)
