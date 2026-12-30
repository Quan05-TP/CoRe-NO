"""Frozen development audit on ten *previously used* systems only."""
from collections import defaultdict
from pathlib import Path
import torch,numpy as np,sys
from reach53.budget import configure
from . import compare79 as c,score78,score77,score76,inspect77 as src
from .registry import ar,table,SLOTS,TICKS
from .report69 import archive
from .report import read

H78="7f2740a2c55ea049ab02bae8aba241df42d1b164ace14a75ac313ffc1ec91712"
READ=c.NEW+("Hard77","Mix77","Impulse","BlendHalf","H53","Trace","AKR","Kriging","NoPast","Zero")
ORDERS=c.ORDERS+("Even77","Pair77","Marginal","GlobalLaw","Dense","Along0","Along1")


@torch.no_grad()
def run(home,i,root):
    configure()
    records=[]
    for t in TICKS:
        reader=c.old.build(home,i,t,"read")
        policy=c.old.build(home,i,t,"buy")
        net=reader[0][0][0]
        for stage,key in [("field",H78),("field",src.KEY),*src.KEYS.items()]:
            mod=score78 if key==H78 else (score77 if key==src.KEY else score76)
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
                book0=c.history(g,h,net)
                oldbook=book0[-1]
                dec=c.prices(g,x,book0).argmin(-2)
                prev79=c.r.decision(g,x,oldbook).argmin(-2)
                memory=c.old.fe.setup(g,h)
                older=c.old.order(g,x,memory,policy[-1])[...,0].argmin(-1)
                parts=[dec,prev79[...,[c.r.POLICIES.index(k)for k in ("Even77","Pair77")]],older[...,None]]
                for k in ORDERS[len(c.ORDERS)+3:]:parts.append(act[...,old.ACTIONS.index(k),None])
                pick=torch.cat(parts,-1)
                values=[]
                for j in range(3):
                    q=torch.cat((x,v[:,:,j]),-1)
                    z=c.extract(g,j,q,net,book0)
                    s=c.r.response(j,c.r.current(g,j,q,net,oldbook),oldbook)
                    ref=s[...,[len(c.r.METHODS)+k for k in (1,3)],:]
                    u=c.old.responses(g,j,q,memory,f[:,:,j,old.READERS.index("H53")],reader[-1])[0][...,:1,:]
                    controls=f[:,:,j,[old.READERS.index(k)for k in READ[len(c.NEW)+3:]]]
                    values.append(torch.cat((z,ref,u,controls),-2))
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
        print(p,*[round(vals["Forecast79",r],5)for r in ("Oriented","Round79","Single79","Mix77","Hard77","Impulse","H53","AKR","Trace")],
              "joint",min(vals,key=vals.get),round(min(vals.values()),5))
    table(root/"replay.csv",out)
    archive(home,root,["replay.csv"]+[f"unit{i}.csv"for i in SLOTS],"develop79_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(stage))
    else:run(Path(path),int(slot),Path(stage))
