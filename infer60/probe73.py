"""Development diagnostics only. No access to newly reserved instruments."""
import sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from . import probe72 as dev, laws72 as sims, book70 as b, compare72 as exp
from . import offsets73 as o, subspace63 as old, transport72 as spectral
from .registry import table,ar,SLOTS
from .reduce import cost
from .report69 import archive

LABELED=dev.DEV+sims.NAMES
KEY="e3a52967b7f9a89fb90d3dbacb983eecc57d205bed5e38035956774d019ed083"
VAR=("Full","Reverse","Symmetric","Space","Flat","Once")
METHODS=("Zero","SelfScale","AKR","Subspace","NoDispersion","Unconditional","Flux")+VAR+(
 "SmallRidge","LargeRidge","Half","ShellHalf","Slow")


def data(home,inv,p,g):
    if p in dev.DEV:return dev.data(home,inv,p,g,"cuda")
    book=sims.inventory(home,KEY)
    def get(role):return torch.as_tensor(sims.get(home,book,p,g,role),device="cuda")
    h,pilot=get("history"),get("pilot")
    q=torch.cat((pilot[:,:,None].expand(-1,-1,6,-1),get("extra")),-1)
    return h,pilot,q,get("answer")


def trial(g,h,q,t,anchor,base):
    raw=o.raw(h,g)
    maps=[o.reconstruct(raw,"Full"if k=="Symmetric"else k)for k in VAR]
    for j in range(len(maps)):
        z=maps[j]
        if VAR[j]=="Symmetric":
            z[:,1]=.5*(z[:,1]+z[:,1].flip((-2,-1)).roll((1,1),(-2,-1)))
        maps[j]=z/z[:,0:1,:1,:1].clamp_min(1.e-10)
    prior=spectral.features(h,g,cycles=7)
    for a in range(6):
        v=q[:,:,a].contiguous()
        w=b.ex.packets(anchor,v,g,a).double()
        akr=b.ex.krige(v,g,a).double()
        l=base.adjust(v.flatten(0,1),w.flatten(0,1),a)[0]
        st=[l[:,old.READERS.index(k)].view_as(w).double()for k in (old.PRIMARY,"NoDispersion","Unconditional")]
        fl=o.current(prior,g,a,v,.026)[0]
        out=[o.current(m,g,a,v)[0]for m in maps]
        extra=[o.current(maps[0],g,a,v,r)[0] for r in (.003,.18)]
        items=[torch.zeros_like(w),w,akr,*st,fl,*out,*extra,(w+out[0])*.5,
               (st[-1]+out[0])*.5,(st[-1]+w)*.5]
        assert len(items)==len(METHODS)
        p=torch.stack(items,2)
        assert p.isfinite().all()
        yield cost(p-t[:,:,None]).sum((0,1)).cpu().numpy()


@torch.no_grad()
def run(home,i,folder):
    configure()
    inv=b.identities(home)
    anchor=b.replay.old_model(home,i,"SelfScale","fixed","cuda")
    plans=[(p,g)for p in LABELED for g in sims.GAPS]
    rows=[]
    for p,g in plans[i::8]:
        h,pil,q,t=data(home,inv,p,g)
        oldbase=old.Continue(g,"cuda",multiple=False)
        vals=[]
        for j in range(0,len(h),40):
            cut=slice(j,j+40)
            vals.append(np.stack(list(trial(g,h[cut],q[cut],t[cut],anchor,oldbase))))
        z=np.stack(vals).sum(0)
        for l,r in list(zip(b.NAMES,z))+[("All",z.sum(0))]:
            u=r/r[0]
            for k,(v,w) in zip(METHODS,u):
                rows.append(dict(slot=i,panel=p,gap=g,layout=l,reader=k,center=v,full=w))
        print("complete",i,p,g,len(h),flush=True)
    table(home/folder/(str(i)+".csv"),rows)
    print("end",i,flush=True)


def collect(home,folder):
    from .report import read
    vals=[r for j in SLOTS for r in read(home/folder/(str(j)+".csv"))]
    assert len(vals)==len(LABELED)*2*7*len(METHODS)
    for g in (14,4):
        print(g,*METHODS,flush=True)
        for p in LABELED:
            row=[r for r in vals if int(r["gap"])==g and r["panel"]==p and r["layout"]=="All"]
            print(p,*[round(float(r["center"]),5)for r in row],flush=True)
    root=home/folder/"tables"
    table(root/"development.csv",vals)
    archive(home,root,["development.csv"],"offsets73_")


if __name__=="__main__":
    folder,i,path=sys.argv[1:]
    if i=="collect":collect(Path(path),folder)
    else:run(Path(path),int(i),folder)
