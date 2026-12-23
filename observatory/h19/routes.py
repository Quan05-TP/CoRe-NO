"""Retrospective geometry only. The test reader never receives a density table."""
import json,sys,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import h5py
from ..h15 import maze,acoustic,reader
from ..h15.ranges import request,put,sha,write,read,npfile
from ident import panels

def validate(link):
    M=maze.M
    h=request(link,0,65536,M["size"])[0]
    if sha(h)!=M["header"]:raise ValueError("archive version")
    with h5py.File(acoustic._Header(h.ljust(8388608,b"\0"),M["size"]),"r")as g:
        field=g["t0_fields/density"]
        if field.shape!=(100,256,256)or field.id.get_offset()!=16777216:raise ValueError("density")
        if field.dtype.str!="<f4"or field.chunks:raise ValueError("storage")

def fetch(out,row):
    key,url,j,i=row
    dst=out/(key+".npz")
    if dst.exists():return
    body=request(url,16777216+i*acoustic.BLOCK,acoustic.BLOCK,maze.M["size"])[0]
    rho=np.frombuffer(body,dtype="<f4").reshape(256,256)
    if not np.all((rho==3.)|(rho==1000003.)):raise ValueError(np.unique(rho)[:7])
    npfile(dst,mask=rho>100,raw=sha(body))

def collect(out):
    rows=maze.plan()
    for url in set(r[1]for r in rows):validate(url)
    with ThreadPoolExecutor(4)as pool:
        for i,_ in enumerate(pool.map(lambda r:fetch(out,r),rows)):
            if i%10==9:print("density",i+1,flush=True)

if __name__=="__main__"and sys.argv[1]=="fetch":collect(Path(sys.argv[2]))


EDGE=np.rint(np.linspace(0,256,21)).astype(int)
UNIT=(2/256)/(4/201)
CENTRAL=slice(8,12)
PLANS=("FourHybrid","Thermal1Now")
def rect(x):
    return slice(EDGE[x],EDGE[x+1])

def maps():
    # Earliest times dominate because the measurement cells are fixed.
    masks={}
    for layout in PLANS:
        per={}
        for i,j,k in reader.geometry(layout):
            per[(i,j)]=min(k,per.get((i,j),0))
        for k in sorted(set(per.values())):
            mask=np.zeros((256,256),bool)
            for (i,j),l in per.items():
                if k==l:mask[rect(i),rect(j)]=True
            masks[layout,k]=mask
    return masks

def min_time(rho,masks):
    from skimage.graph import MCP_Geometric
    w=UNIT*np.sqrt(rho)*.5
    p={k:np.inf for k in PLANS}
    for (name,t),m in masks.items():
        # The 8-neighbor graph interpolates slowness between pixel
        # centers. It is a discrete diagnostic, not an eikonal bound.
        a=MCP_Geometric(w).find_costs(np.argwhere(m).tolist())[0]
        p[name]=np.minimum(p[name],t+a)
    return p

def regional(times,density,truth,cut):
    h=truth**2
    n=times<=cut
    cells=panels.coarsen(n[None])[0,CENTRAL,CENTRAL]
    free=panels.coarsen((density<100)[None])[0,CENTRAL,CENTRAL]
    f=free>0
    return np.array([n[rect(8).start:rect(11).stop,rect(8).start:rect(11).stop].mean(),
                     (cells>0).mean(),(cells>.5).mean(),f.mean(),(f&(cells>0)).mean(),
                     h[cells>0].sum(),h[cells==0].sum(),h[f].sum(),h[~f].sum()])


def report(root,out,dest):
    masks=maps()
    records=collections.defaultdict(list)
    homogeneous=min_time(np.full((256,256),3.),masks)
    checks={}
    for key,url,j,i in maze.plan():
        raw=read(out/(key+".npz"))
        h=raw["mask"]
        rho=np.where(h,1000003.,3.)
        checks[key]=str(raw["raw"])
        if sha(rho.astype("<f4").tobytes())!=checks[key]:raise ValueError(key)
        p=min_time(rho,masks)
        block=np.vstack([read(root/"maze"/key/f"{k}.npz")["y"]for k in range(8)])
        assert block.shape==(2,4,4)
        y=block[1].astype(float)-block[0]
        for name in PLANS:
            if not (p[name]>=homogeneous[name]-1.e-5).all():raise ValueError("path speed")
            for t in (1,2):
                for mode,w in (("walls",p),("unobstructed",homogeneous)):
                    row=regional(w[name],rho,y,t)
                    records[f"{name}/{mode}/{t}"].append(row)
    summary={}
    for k,rows in records.items():
        a=np.array(rows)
        q=a.mean(0)
        e=q[5]+q[6]
        summary[k]=dict(fraction=q[0],any_pixel=q[1],majority=q[2],accessible=q[3],
            relative=q[4]/q[3],any_trajectory=int((a[:,1]>0).sum()),
            energy=q[5]/e,nonwall_energy=q[7]/e,n=len(rows))
    write(dest,dict(routes=summary,hashes=checks))

if __name__=="__main__"and sys.argv[1]=="report":report(*map(Path,sys.argv[2:]))
