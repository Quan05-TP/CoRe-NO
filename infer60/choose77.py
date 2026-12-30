"""Exploratory controls. Reads only old H76 panels and H74 training data."""
from pathlib import Path
import sys,torch,csv
import numpy as np
from . import route77 as e,exterior77 as lib,source74,score76,layout74 as l
from .registry import table,ar,SLOTS
from .report69 import archive
from reach53.budget import configure,clock
KEYS={"field":"4271f20c53ec1d17a646b772de93c5f9d44cac50ee402a4cafa9398cba28d4ef","external":"0d619949f33b1d8f53e17ed1da530587e9a342e562fb965a5ff8e8df8fc940b8","replay":"c22a785a7ddec4d396eb7f455a7fad88ad885ab16d42f231c99b1364531f25f0"}
READ=e.METHODS+("Soft77","Hard77","Gain77","Mix77")+lib.MODELS
BUY=e.POLICIES+l.LAYOUTS


@torch.no_grad()
def run(home,root,i):
    configure()
    net=score76.c.old.build(home,i,"fixed","read")[0]
    records=[]
    for stage,key in KEYS.items():
        db=score76.db
        book=score76.card(home,stage,key)[0]
        for name,d,g in db.plans(stage):
            def get(k):return torch.as_tensor(db.data(home,stage,book,name,d,g,k),device="cuda")
            start=clock("cuda")
            h,x,v,y=map(get,("history","pilot","extra","answer"))
            hist=e.history(g,h,net)
            risk=e.decision(g,x,hist)
            assert risk.isfinite().all()
            a=risk.argmin(-2)
            n,t=y.shape[:2]
            fixed=torch.arange(3,device=x.device).expand(n,t,3)
            choices=torch.cat((a,fixed),-1)
            fields=[]
            for j in range(3):
                q=torch.cat((x,v[:,:,j]),-1)
                cand=e.current(g,j,q,net,hist)
                z=e.response(j,cand,hist)
                assert z.isfinite().all()
                fields.append(z)
            error=torch.stack(fields,2)-y[:,:,None,None]
            idx=torch.arange(n,device=x.device)[:,None,None]
            tau=torch.arange(t,device=x.device)[None,:,None]
            for component,fn in (("center",e.ctr),("full",lambda v:v)):
                f=e.rms(fn(error))
                val=f[idx,tau,choices].sum((0,1))/e.rms(fn(y)).sum()
                assert val.isfinite().all()
                for k,rule in enumerate(BUY):
                    records.append(dict(slot=i,record=name,gap=g,component=component,planner=rule,
                        **dict(zip(READ,val[k].tolist()))))
            print("complete",i,name,g,round(clock("cuda")-start,3),flush=True)
    table(root/f"dev{i}.csv",records)
    print("end",i,flush=True)


def collect(home,root):
    v=[list(csv.DictReader(open(root/f"dev{i}.csv")))for i in SLOTS]
    out=[]
    for group in zip(*v,strict=True):
        info={k:group[0][k]for k in ("record","gap","component","planner")}
        scores={k:float(np.mean([float(x[k])for x in group]))for k in READ}
        out.append(dict(**info,**scores))
    table(root/"dev.csv",out)
    for p in sorted({t["record"]for t in out}):
        rows=[t for t in out if t["record"]==p and t["gap"]=="14"and t["component"]=="center"]
        for t in rows:
            if t["planner"]in ("Control77","Local77","Known77"):
                print(p,t["planner"],*[round(t[k],5)for k in READ],flush=True)
        print("best",p,sorted((round(t[k],5),k,t["planner"])for t in rows for k in READ)[:3],flush=True)
    archive(home,root,["dev.csv"]+[f"dev{i}.csv"for i in SLOTS],"choose77_")
    print("verified",len(out),flush=True)


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(stage))
    else:run(Path(path),Path(stage),int(slot))
