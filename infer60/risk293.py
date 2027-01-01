"""H293. Direct audit of adequacy, phase, confidence and failure cases."""
import torch,numpy as np,sys,h5py
from pathlib import Path
from . import score292 as s
from .registry import ar,table,save,SLOTS
from .report69 import archive
STAGE="risk293a"
d=s.d
from .design80 import ctr


def parameters(home,k):
    path=d.data.f.file(home,k)
    info=ar.get(home/d.INPUT/"inventory.json")[k]["source"]
    assert ar.stamp(path)==info["sha"]
    with h5py.File(path,"r")as f:
        h=f["test"if k=="Pulse"else"train"]
        c,g=[s.s.gpu(h[v][:])for v in ("c","k")]
    return c*.005*64/29.,g*.005/58.


def metrics(y,candidates,keep,state,pred):
    mass=y.norm(dim=2)
    hit=mass>0
    n=mass.clamp_min(1.e-50)
    z=(candidates-y[:,:,None]).norm(dim=3)/n[:,:,None]
    best=z.masked_fill(~keep,torch.inf).amin(2)
    radius,lower,size=state[...,0],state[...,1],state[...,2]
    mismatch=state[...,5]
    bound=state[...,9]
    truth=(best<=mismatch)&(mismatch<1.)&hit
    diff=(y-pred).norm(dim=2)
    relative=diff/n
    success=(diff<mass)
    accepted=(bound<.95)
    violation=(relative>bound+1.e-8)&truth
    assert not violation.any()
    return dict(nonzero=hit,mass=mass,relative=relative,err=diff,adequate=truth,violation=violation,
          accepted=accepted,success=success,bound=bound,delta=mismatch,radius=radius,lower=lower,
          duality=radius-lower,size=size,minimum=best,fit=state[...,7])


def summarize(k,t):
    hit=t["nonzero"]
    accept=t["accepted"]
    success=t["success"]
    adequate=t["adequate"]
    valid=hit&accept
    ms=t["mass"]
    rel=t["relative"]
    rows=[]
    for q,w in (("all",torch.ones_like(hit)),("accepted",accept),("rejected",~accept),
           ("adequate",adequate),("miss",~adequate),("agree",t["radius"]<.01),
           ("under",t["bound"]<.05),("wrong",~success),("warning",t["duality"]>.0001)):
        count=int(w.sum())
        def n(x):return int((w&x).sum())
        numerator=float(t["err"][w].sum())
        denom=float(ms[w].sum())
        output=dict(panel=k,subset=q,requests=count,zero=n(~hit),accepted=n(accept),improve=n(success),
             adequate=n(adequate),exceed=n(hit&(rel>t["bound"]+1.e-8)),violations=n(t["violation"]),
             error=numerator/denom if denom>0. else "",mass=denom,loss=numerator)
        for key in ("duality","size","minimum","bound","radius","delta","relative","fit"):
            x=t[key][w&hit].double()
            for tag,z in (("med",.5),("q90",.9),("max",1.)):
                output[key+"_"+tag]=float(torch.quantile(x,z))if len(x)else ""
        rows.append(output)
    return rows


@torch.no_grad()
def run(root,home,i):
    d.b.timecheck()
    for k in d.PARTS[i::8]:
        docs,names=s.validate(home)
        x=s.cone.read(home,k,docs[s.cone.STAGE])
        v=s.var.read(home,k,docs[s.var.STAGE])
        u=s.src.read(home,k,docs[s.src.STAGE])
        w=s.am.read(home,k,docs[s.am.STAGE])
        y=ctr(s.observations(home,k,docs))
        pred=x["pred"][:,:,s.cone.NAMES.index(s.PRIMARY)]
        result=metrics(y,v["bank"],x["keep"],x["state"],pred)
        perf=summarize(k,result)
        n=ar.get(home/d.INPUT/"inventory.json")[k]["n"]
        c,g=parameters(home,k)
        age=torch.tensor([13.,14.],device=y.device,dtype=torch.double)[None]
        diag=[]
        for label,z,j,l,r,m in (("Boundary",w,1,2,5,3),("Source",u,4,5,2,7),("Refine",v,5,6,3,7),("Minimax",x,11,12,10,13)):
            a=z["state"]
            dc=(a[...,j]-c[:,None]).abs()/c[:,None].clamp_min(1.e-15)
            dg=(a[...,l]-g[:,None]).abs()
            dt=(a[...,r]-age).abs()
            diag.append(dict(panel=k,model=label,n=n,speed_med=float(dc.median()),speed_mae=float(dc.mean()),
                   speed10=float((dc<.10).double().mean()),damping_abs=float(dg.mean()),damping_med=float(dg.median()),
                   clock_hit=float((dt==0).double().mean()),age_mae=float(dt.mean()),
                   trace=float((a[...,m]==0).double().mean())))
        # Compare selective success using the same frozen prediction for
        # every score. Preserve both the number and the response mass.
        by=[]
        for rule in ("bound","fit","radius","delta","size","duality"):
            val=result[rule].flatten().double()
            idx=val.argsort(stable=True)
            n=len(idx)
            e=result["err"].flatten()[idx]
            b=result["mass"].flatten()[idx]
            successes=result["success"].flatten()[idx].double()
            for j in (10,25,50,75,90,95,99,100):
                a0=int(n*j/100)
                by.append(dict(panel=k,criterion=rule,coverage=j,success=float(successes[:a0].mean()),
                             error=float(e[:a0].sum()/b[:a0].sum()),mass=float(b[:a0].sum()/b.sum())))
        for key,records in (("diagnostic",diag),("conditional",perf),("selective",by)):
            f=root/(key+"_"+k+".json")
            if f.exists():assert ar.get(f)==records
            else:ar.put(f,records)
        print(k,*[str(perf[0][r])for r in ("requests","accepted","improve","adequate","violations","error")],
             diag[-1]["speed_med"],diag[-1]["clock_hit"])
    print("end",i,flush=True)


def seal(root,home):
    keys=[]
    for key in ("diagnostic","conditional","selective"):
        rows=[]
        for k in d.PARTS:rows+=ar.get(root/(key+"_"+k+".json"))
        table(root/(key+".csv"),rows)
        keys.append(key+".csv")
    ar.put(root/"sealed.json",dict(source=s.EXTRAKEY,names=s.PRIMARY,artifacts={k:ar.stamp(root/k)for k in keys}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*keys,"sealed.json"],"pack293_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
