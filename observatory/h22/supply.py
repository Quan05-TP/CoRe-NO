"""Build a common folded source bank for the masked reconstruction trial.

Order: six sparse endpoint populations, four complete counterfactual
populations, six paired historical-origin simulations. Only the last
six have neighboring time origins. Only the middle four form 2x2 blocks.
No record is associated with a deployment label or a measured test field.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from . import panel,bank as B,blocks,screen,intervention
from ..h21 import matches as H,exterior,select as D
from ..h15.source import norm

NEW=screen.KINDS
CROSS=slice(6,10)
NPAIRED=6
SIZES=(68,68,1056,416)
EXPECTED={"fit":(65536,65536,16384,12288),"cal":(1024,1024,128,256),
          "design":(1024,1024,128,256),"dev":(1024,1024,128,256)}
SOURCES=list(B.SOURCE[:6])+["counterfactual."+s for s in NEW]+list(B.SOURCE[6:])

def pack(cross,root,name,key,n=None):
    paths=blocks.access(cross,name,key)
    if n is not None:paths=paths[:n]
    pieces=[]
    digest=hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
        g=blocks.load(path)
        x=g["x"].astype("<f4")
        a=g["d"].astype("<f4")
        if not np.array_equal(x[:,124:],a[:,B.CENTER]):raise ValueError("target")
        pieces.append(np.column_stack((x,a))if key=="fit"else x)
    rows=np.concatenate(pieces).astype("<f4")
    if len(rows)!=EXPECTED[key][NEW.index(name)] and n is None:raise ValueError((name,key))
    f=root/(key+"."+name+".npy")
    if not f.exists():
        with f.with_suffix(".part").open("wb")as w:np.save(w,rows,allow_pickle=False)
        f.with_suffix(".part").replace(f)
    if not np.array_equal(np.load(f,allow_pickle=False,mmap_mode="r"),rows):
        raise ValueError("cache")
    return dict(file=f.name,source=digest.hexdigest(),rows=len(rows),hash=exterior.digest(f))

def audit_pilots(x,folds):
    reference=panel.pilots(x)
    previous={}
    duplicate={}
    for part,groups in folds.items():
        tab=set()
        zero=0
        size=0
        for g in groups:
            v=g[:,:16].astype("<f4")
            if not np.isfinite(v).all():raise ValueError("pilot")
            good=(v!=0).any(1)
            zero+=int((~good).sum())
            size+=len(v)
            tab.update(panel.pilots(v[good]))
        if reference & tab:raise ValueError("deployment collision "+part)
        old=set()
        for name,v in previous.items():
            if len(tab&v):raise ValueError(("fold collision",part,name,len(tab&v)))
            old.update(v)
        duplicate[part]=dict(rows=size,zeros=zero,within=size-zero-len(tab),overlap=len(old&tab))
        previous[part]=tab
    return duplicate

def stock(sim,folder,cross,root):
    from . import resolvable
    exterior.check(sim)
    repair=resolvable.verify(cross)
    root.mkdir(parents=True,exist_ok=True)
    meta={}
    folds={}
    for key in B.FOLDS:
        prior=B.rows(sim,key)
        links=[]
        for name in NEW:
            r=pack(cross,root,name,key)
            meta[r["file"]]=r
            links.append(np.load(root/r["file"],allow_pickle=False,mmap_mode="r"))
        folds[key]=prior[:6]+links+prior[6:]
    probe,receipt=intervention.prepare(cross,root)
    folds["confirm"]=[probe,-probe[:intervention.ACOUSTIC]]
    pilot=audit_pilots(panel.release(folder),folds)
    doc=dict(files=meta,pilot=pilot,intervention=receipt,resolution=repair,old=exterior.SIM,order=SOURCES,blind=panel.PANEL)
    D.dump(root/"data.json",doc)
    return pilot,exterior.digest(root/"data.json")

def check(sim,root,pin):
    exterior.check(sim)
    if exterior.digest(root/"data.json")!=pin:raise ValueError("stock pin")
    v=json.loads((root/"data.json").read_bytes())
    intervention.read(root,v)
    if v["order"]!=SOURCES or v["blind"]!=panel.PANEL or v["old"]!=exterior.SIM:
        raise ValueError("provenance")
    for name in NEW:
        for key in B.FOLDS:
            n=key+"."+name+".npy"
            if v["files"][n]["hash"]!=exterior.digest(root/n):raise ValueError(n)

def augment(d,bank,mode,device):
    plan=B.geometry(mode)[1]
    if not np.array_equal(plan,H.S.IDS[mode]):raise ValueError("geometry")
    merged=dict(aux={10+i:d["aux"][6+i]for i in range(6)})
    for k in B.FOLDS:
        items=[]
        for i,v in enumerate(bank[k]):
            if len(v)%4 or v.shape[1]!=(640 if k=="fit"else 140):raise ValueError("counterfactual")
            def to(x):return torch.as_tensor(np.array(x,copy=True,order="C"),device=device,dtype=torch.float32)
            x,y=to(v[:,plan]),to(v[:,124:140])
            if k=="fit":
                a=to(v[:,140:])
                if not torch.equal(a[:,B.CENTER],y):raise ValueError("core")
                merged["aux"][6+i]=a
            items.append((x,y))
        merged[k]=d[k][:6]+items+d[k][6:]
    return merged

def data(sim,root,mode,device="cuda"):
    return augment(H.data(sim,mode,device),
            {k:[np.load(root/(k+"."+name+".npy"),allow_pickle=False,mmap_mode="r")for name in NEW]
                for k in B.FOLDS},mode,device)

def small(sim,cross,mode,device="cpu",limit=128):
    def read(name,key):
        v=blocks.load(blocks.access(cross,name,key)[0])
        return (np.column_stack((v["x"],v["d"])) if key=="fit"else v["x"])[:limit]
    d=H.data(sim,mode,device)
    for k in B.FOLDS:d[k]=[(x[:limit].clone(),y[:limit].clone())for x,y in d[k]]
    d["aux"]={k:v[:limit].clone()for k,v in d["aux"].items()}
    return augment(d,{k:[read(name,k)for name in NEW]for k in B.FOLDS},mode,device)

def rows(d):
    many=H.losses.dense_rows(d,NPAIRED)
    for i in range(6,10):
        x,y=many[i]
        s=norm(x)[1]
        size=s.view(-1,4).mean(1,keepdim=True).repeat_interleave(4,0)
        # fit.bundle divides this tag by s. Preserve all four
        # observations in the same nonzero training-only unit.
        many[i]=(x,torch.cat((y[:,:-1],s*s/size),1))
    return many

def draw(counts,n,gen,npaired):
    if len(counts)!=16 or n%64 or npaired!=6:raise ValueError((counts,n,npaired))
    m=n//16
    which=[]
    for i,size in enumerate(counts):
        k=(1 if i<6 else 4 if i<10 else 2)
        if size%k:raise ValueError("group")
        idx=torch.randint(size//k,(m//k,),generator=gen,device=gen.device)
        if k!=1:idx=(idx[:,None]*k+torch.arange(k,device=gen.device)).flatten()
        which.append(idx+sum(counts[:i]))
    return torch.cat(which)

if __name__=="__main__":
    torch.set_num_threads(1)
    print(stock(*map(Path,sys.argv[1:])),flush=True)
