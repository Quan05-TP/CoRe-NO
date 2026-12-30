"""Compact development table on historical records only. Never opens H73 data."""
import sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure,clock
from . import probe73 as dev,compare73 as c,book70 as b
from .registry import SLOTS,TICKS,ar,table
from .report69 import archive

REF=("SelfScale","Zero","NoDispersion","Unconditional")
CONTROLS=("LowNoise","Uniform","Oracle")
# Keep the original retrospective grid, before adding the six gates.
READ=c.NEW[len(c.CHECKED):]+REF
RULES=c.ORIGINAL+b.NAMES+CONTROLS


def batch(h,g,free,q,t,current,prior):
    x,y=b.data.gather(h,g)
    v=c.evaluate(g,x,y,current,pilot=free,paid=q)
    obs=v["choice"][:,[c.SELECT.index(k)for k in c.ORIGINAL]].long()
    field=v["field"][:,:,len(c.CHECKED):]
    a=v["base"]
    n=len(a)
    old=[]
    for j in range(6):
        u=prior.adjust(q[:,:,j].reshape(n,75),a[:,j],j)[0]
        old.append(u[:,[dev.old.READERS.index(k)for k in REF[-2:]]])
    z=torch.cat((field,a[:,:,None],torch.zeros_like(a[:,:,None]),torch.stack(old,1).double()),2)
    static=torch.arange(6,device=h.device).expand(n,-1)
    legacy=prior.decide(free.reshape(n,27))[0][:,[4]]
    use=torch.cat((obs,static,legacy),1)
    delta=z-t.reshape(n,1,1,16)
    loss=c.r.size(c.r.center(delta))
    base=loss[:,0,READ.index("Zero")]
    assert loss.shape==(n,6,len(READ)) and use.shape==(n,len(RULES)-2)
    selected=loss.gather(1,use[:,:,None].expand(-1,-1,len(READ)))
    out=torch.cat((selected,loss.mean(1,True),loss.amin(1,True)),1)
    assert out.shape==(n,len(RULES),len(READ)) and out.isfinite().all()
    return out.sum(0).cpu().numpy(),float(base.sum())


@torch.no_grad()
def run(home,i,root):
    configure()
    assert torch.cuda.device_count()==1
    inv=b.identities(home)
    old={g:dev.old.Continue(g,"cuda",multiple=False)for g in dev.sims.GAPS}
    sums=[]
    for tick in TICKS:
        model=c.init(home,i,tick)
        for g in dev.sims.GAPS:
            for p in dev.LABELED:
                start=clock("cuda")
                h,pilot,q,t=dev.data(home,inv,p,g)
                step=max(1,min(72,1024//pilot.shape[1]))
                nums=[]
                den=[]
                for j in range(0,len(h),step):
                    sl=slice(j,j+step)
                    a,u=batch(h[sl],g,pilot[sl],q[sl],t[sl],model,old[g])
                    nums.append(a)
                    den.append(u)
                arr=np.stack(nums).sum(0)/sum(den)
                np.testing.assert_allclose(arr[:,READ.index("Zero")],1.)
                for m,vals in zip(RULES,arr):
                    for k,v in zip(READ,vals):
                        sums.append(dict(slot=i,clock=tick,panel=p,gap=g,rule=m,reader=k,center=v))
                print("complete",i,tick,g,p,round(clock("cuda")-start,3),flush=True)
    table(home/root/(str(i)+".csv"),sums)
    print("end",i,flush=True)


def collect(home,root):
    from .report import read
    results=[]
    for i in SLOTS:
        rows=read(home/root/(str(i)+".csv"))
        raw=np.array([float(d["center"])for d in rows])
        arr=raw.reshape(len(TICKS),2,len(dev.LABELED),len(RULES),len(READ))
        assert np.isfinite(arr).all() and (arr>=0).all()
        results.append(arr)
    full=np.stack(results)
    out=[]
    seeds=[]
    for t,tick in enumerate(TICKS):
        for s,g in enumerate(dev.sims.GAPS):
            for j,p in enumerate(dev.LABELED):
                x=full[:,t,s,j]
                v=x.mean(0)
                for k,n in enumerate(RULES):
                    for m,f in enumerate(READ):
                        out.append(dict(clock=tick,panel=p,gap=g,rule=n,reader=f,
                                      center=v[k,m],sd=x[:,k,m].std(ddof=1)))
                for i,row in enumerate(x):
                    for k in (0,RULES.index("Uniform")):
                        seeds.append(dict(clock=tick,panel=p,gap=g,slot=i,rule=RULES[k],
                                      **dict(zip(READ,row[k]))))
                if g==14:
                    keys=["H73Gain","H73Direct","H73NoRecord","H73NoLaw","SelfScale",
                          "KrigingGPU","Zero","NoDispersion","Unconditional","Dynamic","Reweighted"]
                    print(tick,p,*[round(v[0,READ.index(k)],5)for k in keys],
                          "uniform",round(v[-2,0],5),"best",READ[v[0].argmin()],
                          RULES[v[:-1,0].argmin()],flush=True)
    folder=home/root/"tables"
    table(folder/"grid.csv",out)
    table(folder/"seeds.csv",seeds)
    archive(home,folder,["grid.csv","seeds.csv"],"develop73_")


if __name__=="__main__":
    root,i,home=sys.argv[1:]
    if i=="collect":collect(Path(home),root)
    else:run(Path(home),int(i),root)
