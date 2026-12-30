"""Static role splits and checks of new material/test geometry archives."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53 import archive as ar
from . import grid68 as geo,fetch70 as source,read70,solver70
from .slice69 import readat
from .book69 import checked

ORIGIN="b00c88ac7fb531a30c083af50f8068d2d4487a26c593b634fb243451b8b0d156"
FOLDER="holdout70a"
NAMES=("Seismic","Geometry")
N=(72,2)
ROLES=("pilot","history","extra","answer")
END=dict(Seismic=tuple(range(32,97,8)),Geometry=tuple(range(32,705,32)))
GRID=dict(Seismic=((72,120),(64,96,128)),Geometry=((80,128,176),)*2)


def count(p):return N[NAMES.index(p)]*len(GRID[p][0])*len(GRID[p][1])*len(END[p])


def capture(z,p,g):
    assert z.dtype==np.float32
    def sample(ix):
        assert ix.shape[-1]==3 and ix.dtype.kind=="i"
        assert np.all(ix>=0)and np.all(ix<np.array((*z.shape[1:],z.shape[0])))
        return readat(z,ix)
    plan=geo.layout("Cavity",g)
    hist,a,b=geo.source_book("Cavity",g)
    assert hist[:,2].max()<min(END[p])+plan[...,2].min()
    s,t=GRID[p]
    rows=[]
    for i in s:
        for j in t:
            base=np.array([(i,j,k)for k in END[p]])
            v=sample(plan[None]+base[:,None,None])
            y=sample(geo.TARGET[None]+base[:,None]).astype("d")
            u=sample(hist+np.array((i,j,0)))
            assert u[a].shape==(32,6,75)and u[b].shape==(32,2,16)
            assert v.shape==(len(END[p]),6,75) and np.all(v[:,:1,:27]==v[:,:,:27])
            rows.append((v[:,0,:27],u,v[:,:,27:],y[:,16:]-y[:,:16]))
    return dict(zip(ROLES,map(np.stack,zip(*rows))))


def records(home,p):
    if p=="Geometry":
        for i,(label,z)in enumerate(read70.cases(home/source.SOURCE)):
            yield dict(family=i,geometry=label),z
    else:
        assert p=="Seismic"
        for row,v,z in solver70.waves(home):
            yield dict(row,medium=ar.sha(v.tobytes())),z


def path(home,p,g,role):
    return home/FOLDER/p/(role+str(g)+".npz")


def curate(home,p):
    torch.set_num_threads(1)
    assert p in NAMES
    start=time.monotonic()
    root=home/source.SOURCE
    doc=checked(root/"public.json",ORIGIN)
    for name,r in doc.items():
        assert name in source.FILES and ar.stamp(root/name)==r["sha"]
    dest=home/FOLDER/p
    rows=[]
    values={g:{k:[]for k in ROLES}for g in geo.GAPS}
    for i,(info,z)in enumerate(records(home,p)):
        assert np.isfinite(z).all()
        rows.append(dict(info,index_in_panel=i,field=ar.sha(z.tobytes())))
        for g in geo.GAPS:
            for k,a in capture(z,p,g).items():values[g][k].append(a)
        print("record",p,i+1,flush=True)
    assert len(rows)==N[NAMES.index(p)]and len(set(d["field"]for d in rows))==len(rows)
    files={}
    for g in geo.GAPS:
        for k,items in values[g].items():
            v=np.concatenate(items)
            assert len(v)*len(END[p])==count(p)
            files[k+str(g)]=ar.pack(path(home,p,g,k),v=v)
    f=dest/"proof.json"
    ar.put(f,dict(origin=ORIGIN,panel=p,grid=GRID[p],times=END[p],count=count(p),runs=rows,files=files))
    print("prepared",p,count(p),ar.stamp(f),round(time.monotonic()-start,3),flush=True)


def lock(home):
    groups={}
    for p in NAMES:
        f=home/FOLDER/p/"proof.json"
        d=ar.get(f)
        assert d["origin"]==ORIGIN and d["panel"]==p and d["count"]==count(p)
        assert len(d["runs"])==N[NAMES.index(p)] and tuple(d["times"])==END[p]
        for k,h in d["files"].items():assert ar.stamp(f.with_name(k+".npz"))==h
        groups[p]=ar.stamp(f)
    inv=home/FOLDER/"inventory.json"
    ar.put(inv,dict(files=groups,origin=ORIGIN))
    print("H70 inventory",ar.stamp(inv),flush=True)


def get(home,key,p,g,role):
    assert p in NAMES and role in ROLES and g in geo.GAPS
    v=checked(home/FOLDER/"inventory.json",key)
    d=checked(home/FOLDER/p/"proof.json",v["files"][p])
    assert d["origin"]==v["origin"]==ORIGIN
    return ar.load(path(home,p,g,role),d["files"][role+str(g)])["v"]


if __name__=="__main__":
    home,p=sys.argv[1:]
    if p=="lock":lock(Path(home))
    else:curate(Path(home),p)
