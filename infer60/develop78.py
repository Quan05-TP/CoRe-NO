"""Frozen development audit on eight *previously used* systems only."""
from collections import defaultdict
from pathlib import Path
import torch,numpy as np,sys
from reach53.budget import configure
from . import compare78 as c,score77,score76,inspect77 as src
from .registry import ar,table,SLOTS,TICKS
from .report69 import archive
from .report import read

READ=c.NEW+("Hard77","BlendHalf","H53","Trace","AKR","Kriging","NoPast","Zero")
ORDERS=c.ORDERS+("Pair77","GlobalLaw","Dense","Along0","Along1")


@torch.no_grad()
def run(home,i,root):
    configure()
    records=[]
    for t in TICKS:
        reader={k:c.nn.get(home,i,t,0,k)[0]for k in c.nn.MODELS}
        policy={k:c.nn.get(home,i,t,1,k)[0]for k in c.nn.ACTIONS}
        for stage,key in [("field",src.KEY),*src.KEYS.items()]:
            mod=score77 if key==src.KEY else score76
            db,tr,old=mod.db,mod.tr,mod.c
            book,order,pred=mod.card(home,stage,key)
            for p,d,g in db.plans(stage):
                label=db.label(p,d,g)
                if g!=14:continue
                def get(k):return torch.as_tensor(db.data(home,stage,book,p,d,g,k),device="cuda")
                y,h,x,v=map(get,("answer","history","pilot","extra"))
                n,ticks=y.shape[:2]
                w=y.new_ones((n,1,1,1))
                if p=="Vortex":w[:80]*=.5
                act=torch.as_tensor(tr.archive(home,i,t,label,order)["action"],device=y.device).long()
                f=torch.as_tensor(tr.archive(home,i,t,label,pred)["field"],device=y.device)
                hist=c.fe.setup(g,h)
                dec=c.order(g,x,hist,policy).argmin(-2)
                if key!=src.KEY:
                    base=score76.c.old.build(home,i,t,"read")[0]
                    hist0=c.old.e.history(g,h,base)
                    a=c.old.e.decision(g,x,hist0)[...,0].argmin(-1)
                else:a=act[...,0]
                parts=[dec,a[...,None]]
                for k in ORDERS[len(c.ORDERS)+1:]:parts.append(act[...,old.ACTIONS.index(k),None])
                pick=torch.cat(parts,-1)
                values=[]
                for j in range(3):
                    q=torch.cat((x,v[:,:,j]),-1)
                    z,_=c.responses(g,j,q,hist,f[:,:,j,old.READERS.index("H53")],reader)
                    if key!=src.KEY:
                        e=c.old.e
                        backup=e.response(j,e.current(g,j,q,base,hist0),hist0)[...,1,:]
                    else:backup=f[:,:,j,0]
                    controls=f[:,:,j,[old.READERS.index(k)for k in READ[len(c.NEW)+1:]]]
                    values.append(torch.cat((z,backup[...,None,:],controls),-2))
                fields=torch.stack(values,2)
                delta=fields-y[:,:,None,None]
                I=torch.arange(n,device=y.device)[:,None,None]
                J=torch.arange(ticks,device=y.device)[None,:,None]
                scores=[]
                for func in (src.center,lambda r:r):
                    err=src.norm(func(delta))
                    den=(src.norm(func(y))*w[:,:,0,0]).sum()
                    scores.append(((err[I,J,pick]*w).sum((0,1))/den).cpu().numpy())
                for j,name in enumerate(ORDERS):
                    for k,mode in enumerate(READ):
                        records.append(dict(slot=i,clock=t,gap=g,record=p,buy=name,read=mode,
                             center=scores[0][j,k],full=scores[1][j,k]))
                print("complete",i,t,p,g,flush=True)
    table(root/f"unit{i}.csv",records)
    print("end",i,flush=True)


def collect(home,root):
    pool=defaultdict(list)
    keys=("clock","gap","record","buy","read")
    out=[]
    for i in SLOTS:
        for row in read(root/f"unit{i}.csv"):pool[tuple(row[k]for k in keys)].append(row)
    for label,rows in pool.items():
        assert len(rows)==8 and {int(r["slot"])for r in rows}==set(SLOTS)
        out.append(dict(zip(keys,label),**{m:np.mean([float(v[m])for v in rows])for m in ("center","full")}))
    for p in sorted(set(row["record"]for row in out)):
        vals={(r["buy"],r["read"]):r["center"]for r in out if r["clock"]=="fixed"and r["record"]==p}
        print(p,*[round(vals["Marginal",r],5)for r in ("Impulse","NoOperator","NoBlocks","Hard77","H53","AKR","Trace")],
              "joint",min(vals,key=vals.get),round(min(vals.values()),5))
    table(root/"replay.csv",out)
    archive(home,root,["replay.csv"]+[f"unit{i}.csv"for i in SLOTS],"develop78_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(stage))
    else:run(Path(path),int(slot),Path(stage))
