"""Development-only evaluation of the periodogram components. No H72 field access."""
import sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from . import book70 as b,roles71 as channel,transport72 as tr
from .book70 import ar,SLOTS,table,ex

PUB="ae5f784564dffdcb3fb0750008932e7c1ae9d30668355e0c98080506fdc2c0b1"
PRIOR="f44a6aedeb137f7ac72c9534b1d6220997ae6ba6efe3fcda0e842d5a6741dc8d"
DEV=b.PANELS+("PIV1","PIV4")
VAR=("Full","NoDrift","Permute","SpaceOnly","RawWindow")
CAND=("Zero","SelfScale","AKR")+VAR+("SmallRidge","BigRidge","Fused")


def data(home,inv,p,g,device):
    def get(role):
        if p in b.PANELS:v=b.arrays(home,inv,p,g,role)
        else:v=channel.get(home,channel.manifest(home,PUB),int(p[-1]),g,role)
        return torch.as_tensor(v,device=device)
    h=get("history")
    pilot=get("pilot")
    paid=torch.cat((pilot[:,:,None].expand(-1,-1,6,-1),get("extra")),-1)
    return h,pilot,paid,get("answer")


def rms(z):return z.square().mean(-1).sqrt()


def ctr(z):return z-z.mean(-1,True)


def maps(h,g):
    return {s:torch.cat([tr.features(a,g,variant=s)for a in h.split(56)],0)for s in VAR}


def runset(net,h,q,target,g):
    cls=maps(h,g)
    x,y=b.data.gather(h,g)
    res=[]
    for a in range(6):
        v=torch.cat((x[:,:,a],q[:,:,a]),1)
        m=ex.packets(net,v,g,a).double()
        k=ex.krige(v,g,a).double()
        alls=[torch.zeros_like(m),m,k]
        info={}
        for s in VAR:
            w,confidence,loss=tr.operator(cls[s],g,a)
            if s=="Full":info=dict(predicted=confidence,residual=loss)
            alls.append(tr.apply(v,w,g,a))
        for reg in (.00010,.13):
            w=tr.operator(cls["Full"],g,a,reg)[0]
            alls.append(tr.apply(v,w,g,a))
        alls.append(.5*(m+alls[3]))
        bank=torch.stack(alls,2)
        assert bank.isfinite().all()and bank.shape[2]==len(CAND)
        truth=torch.cat([y.double(),target],1)[:,:,None]
        denom=rms(ctr(truth))
        err=rms(ctr(bank-truth))
        raw=rms(bank-truth)
        dc=rms(truth)
        # Historical residuals are optimistic for the spectral family.
        # These diagnostic summaries must never train the transfer models.
        known=err[:,:32].mean(1)
        n=len(known)
        held=err[:,32:].mean(1)
        oracle=held.amin(1)
        chosen=held[torch.arange(n,device=q.device),known.argmin(1)]
        ci=info["predicted"]
        col=dict(held=held,known=known,oracle=oracle,chosen=chosen,sd=denom[:,32:].mean(1)[:,0],
                 external=denom[:,:32].mean(1)[:,0],raw=raw[:,32:].mean(1),dc=dc[:,32:].mean(1)[:,0],
                 explained=ci,remaining=info["residual"])
        res.append(col)
    def pooled(k):return torch.cat([z[k]for z in res],0)
    n=pooled("sd").sum()
    return (pooled("held").sum(0)/n).tolist(),(pooled("known").sum(0)/pooled("external").sum()).tolist(),(
       pooled("raw").sum(0)/pooled("dc").sum()).tolist(),[float(pooled(k).sum()/n)for k in ("oracle","chosen")],[
           float(pooled(k).mean())for k in ("explained","remaining")]


@torch.no_grad()
def run(folder,i,home):
    assert i in SLOTS and torch.cuda.device_count()==1
    inv=b.identities(home)
    net=b.replay.old_model(home,i,"SelfScale","fixed","cuda")
    report=[]
    for p in DEV:
        for g in (14,4):
            h,x,q,y=data(home,inv,p,g,"cuda")
            scores,hist,raw,extra,cal=runset(net,h,q,y,g)
            print("complete",i,p,g,*[round(v,4)for v in scores],flush=True)
            for j,k in enumerate(CAND):
                report.append(dict(slot=i,panel=p,gap=g,method=k,center=scores[j],history=hist[j],
                   full=raw[j],oracle=extra[0],chosen=extra[1],explained=cal[0],remaining=cal[1]))
    table(home/folder/(str(i)+".csv"),report)
    print("end",i,flush=True)


def collect(home,folder):
    import csv
    from .report68 import average
    rows=[r for i in SLOTS for r in csv.DictReader((home/folder/(str(i)+".csv")).open())]
    assert len(rows)==8*len(DEV)*2*len(CAND)
    values=list(average(rows,("panel","gap","method")))
    table(home/folder/"mean.csv",values)
    for g in (14,4):
        print("gap",g,*CAND,"best","pick",flush=True)
        for p in DEV:
            picks={r["method"]:r for r in values if r["panel"]==p and int(r["gap"])==g}
            row=picks["Full"]
            print(p,*[round(picks[s]["center"],4)for s in CAND],round(row["oracle"],4),
               round(row["chosen"],4),flush=True)


if __name__=="__main__":
    job,i,root=sys.argv[1:]
    configure()
    if i=="collect":collect(Path(root),job)
    else:run(job,int(i),Path(root))
