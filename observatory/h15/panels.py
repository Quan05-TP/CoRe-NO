"""Same data for all readers, with source-control and test-only interfaces."""
import torch,numpy as np
from . import pack,source,paired,multi
from .source import rms,norm
SOURCES=(("wave","flow"),("widewave","wideflow"),("transport","thermalV"))
EXTRA=("reflect","noslip")
FAMILIES=("wave","flow")

def normalize(x,plan):
    """Keep all main-scalar information up to origin and scale.
    For vector channels account for their own units and keep signs."""
    if np.max(plan[:,3])==0:return x
    z,s=multi.normalize(x,plan)
    return z*s

def sources(root,name,view="all"):
    if view not in ("all","first","wide","last","match","complete","pair","common"):
        raise ValueError(view)
    available=[i for i,(a,b)in enumerate(SOURCES)
        if pack.on_grid(pack.layout(name),pack.SETTINGS[a][2]) is not None]
    if view=="first":available=available[:1]
    if view=="wide":available=[1]
    if view=="last":available=[2]
    pairs=[SOURCES[i]for i in available]
    if view=="match":return [EXTRA]
    if view=="common":
        if 1 not in available:raise ValueError("missing scalar archive")
        return [SOURCES[1],SOURCES[2],EXTRA]
    if view=="pair":return [SOURCES[2],EXTRA]
    if view=="complete":return pairs+[EXTRA]
    return pairs

def rows(root,n,name,device):
    base=root/"panels"/n
    p=torch.as_tensor(np.load(base/(name+".npy")),device=device)
    d=torch.as_tensor(np.load(base/"meta.npy"),device=device)
    assert len(p)==len(d)
    return normalize(p,pack.layout(name)),d[:,:16].contiguous(),d[:,16].long()

def dataset(root,name,view="all",mode="both",device="cuda",maxdev=4096):
    data={k:[]for k in ("fit","dev","cal","design")}
    for solver in sources(root,name,view):
        for n,fam in zip(solver,FAMILIES):
            if mode not in ("both",fam):continue
            x,y,m=rows(root,n,name,device)
            for subset,i in (("fit",3),("dev",0),("cal",2),("design",1)):
                ix=torch.where(m>=3 if i==3 else m==i)[0]
                if subset=="dev" and len(ix)>maxdev:
                    ix=ix[torch.linspace(0,len(ix)-1,maxdev,device=device).long()]
                data[subset].append((x[ix],y[ix]))
    return data

def public(root,name,panel,device="cuda"):
    if panel not in ("oldAcoustic","oldRB","oldDev"):raise ValueError("development only")
    plan=pack.layout(name)
    with np.load(root/"wide"/(panel+".npz")) as d:
        z=d["x"].reshape(len(d["x"]),-1)
        if np.any(plan[:,3]):
            with np.load(root/"vel"/(panel+".npz"))as v:
                assert np.array_equal(d["group"],v["group"])
                z=np.column_stack((z,v["velocity"].reshape(len(z),-1)))
        x=torch.as_tensor(z[:,multi.index(plan)],device=device)
        y=torch.as_tensor(d["y"],device=device)
    return normalize(x,plan),y

def collect(root,name,view="all",mode="both"):
    d=dataset(root,name,view,mode)
    tests={}
    for s in ("oldAcoustic","oldRB","oldDev"):
        x,y=public(root,name,s)
        if x.isfinite().all():tests[s]=(x,y)
    for i,(x,y)in enumerate(d["cal"]):tests["source"+str(i)]=x[:4096],y[:4096]
    return d,tests
