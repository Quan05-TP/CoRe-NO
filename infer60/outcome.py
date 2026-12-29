"""Release 3. Score every packet, retaining the trajectory as resampling unit."""
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from .registry import ar,thefile,table,TICKS,NAMES,save
from .prospect import MODEL,STRATEGY,CHOICE,manifest,EQUATIONS,N,ROWS
from .companion import sealed,predictions
from .geometry import FIELDS
from .reduce import center,cost,norm

EXPANDED=STRATEGY+("Uniform","Matched","Hindsight")
OUT="outcome61a"
STEP=ROWS//N
MJ=MODEL.index("NoAnchor")
BJ=STRATEGY.index("Back")
GJ=MODEL.index("Gradient")


def grouped(x):
    return x.reshape(N,STEP,*x.shape[1:]).sum(1)


def truth(home,reg,p):
    z=ar.load(thefile(home/"answer61a",p),reg[p]["answer"])
    assert set(z)=={"y","pitch","era","row"} and z["y"].shape==(ROWS,16)
    assert np.array_equal(z["row"],np.arange(N).repeat(STEP))
    assert np.isfinite(z["y"]).all()
    return z


def tt(a,dtype=torch.double):
    return torch.as_tensor(a,device="cuda",dtype=dtype)


@torch.no_grad()
def run(home,dest,slot,key):
    configure()
    assert torch.cuda.device_count()==1
    rec,locked=sealed(home,key)
    reg=manifest(home)
    ledger={}
    diagnostics=[]
    layouts=[]
    strata=[]
    for p in EQUATIONS:
        data=truth(home,reg,p)
        ticket=locked["tickets"][str(slot)]["files"][p]
        action=ar.load(thefile(home/CHOICE/str(slot),p),ticket)
        y=tt(data["y"])
        target=cost(y)
        index=torch.arange(ROWS,device="cuda")
        for j,tick in enumerate(TICKS):
            pick=tt(action["picks"][j],torch.long)
            assert pick.shape==(ROWS,len(STRATEGY))
            for k,u in enumerate(NAMES):assert (pick[:,STRATEGY.index(u)]==k).all()
            a=pick[:,0]
            f=torch.nn.functional.one_hot(a,6).double()
            fit,tag=predictions(home,slot,tick,p,rec)
            x=tt(np.stack([fit[k]for k in MODEL],1))
            assert x.shape==(ROWS,len(MODEL),6,16)
            e=cost(x-y[:,None,None,:])
            assert torch.isfinite(e).all()
            assert torch.allclose(e[:,MODEL.index("Zero")],target[:,None])
            # one complete, counterfactual table per trial
            grid=e.gather(2,pick[:,None,:,None].expand(-1,len(MODEL),-1,2))
            actual=grid[:,:,0]
            fixed=e[:,0]
            assert torch.equal(actual,e[index,:,a])
            assert torch.equal(grid[:,:,BJ],e[:,:,3])
            independent=(f.mean(0)[None,:,None]*fixed).sum(1)
            dec=torch.cat([grid[:,0],torch.stack([
                fixed.mean(1),independent,fixed.amin(1)],1)],1)
            base=actual[:,GJ,0]
            risk=actual[:,0,0]
            new=x[index,0,a]
            old=x[index,GJ,a]
            posterior=x[index,MODEL.index("Posterior"),a]
            t=tt(tag)[index,a]
            s={key:t[:,k] for k,key in enumerate(FIELDS)}
            truth_cover=norm(center(y-posterior))<=s["predicted_rms"]
            shift=norm(center(new-old))
            active=(shift>1.e-9*norm(center(old)).clamp_min(1.e-15))
            proof=tt(action["statistics"])
            lower=proof[:,1].clone()
            lower.scatter_(1,a[:,None],torch.inf)
            upper=proof[index,0,a]
            certified=(upper<lower.amin(1))&(~tt(action["flat"],torch.bool))
            gap=(upper-proof[:,1].amin(1)).clamp_min(0.)
            den=target[:,0].sum()
            def ratio(q):return (q.sum()/den).item()
            def mean(q):return q.double().mean().item()
            def subset(q,keep):
                if not keep.any():return ""
                return q.double()[keep].mean().item()
            keyrow=dict(tick=tick,slot=slot,panel=p)
            helpful=(risk<base)&active
            worse=(risk>base)&active
            # The projection guarantee applies when the realized target is
            # in the ball, up to storage and addition of the same DC term.
            tol=2.e-6*(norm(old)+norm(new)+target[:,0])+1.e-18
            assert not ((risk>base+tol)&active&truth_cover).any()
            diagnostics.append(dict(**keyrow,constant=mean(s["constant"]),eligible=mean(s["eligible"]),
                changed=mean(active),helps=mean(helpful),hurts=mean(worse),strict=mean(s["strict"]),
                gain=ratio((base-risk).clamp_min(0.)),harm=ratio((risk-base).clamp_min(0.)),
                cover=mean(truth_cover),cover_changed=subset(truth_cover,active),
                threshold=ratio(s["predicted_rms"]),prior=ratio(s["before"].sqrt()),
                posterior=ratio(norm(center(y-posterior))),certified=mean(certified),
                sq_regret=gap.sum().item()/target[:,0].square().sum().item(),
                overlap=mean(s["overlap"]),compatible=mean(s["compatibility"]),
                above=mean(risk<target[:,0]),untouched=mean(norm(new-old)<=1.e-15)))
            for a0,name in enumerate(NAMES):
                layouts.append(dict(**keyrow,action=name,frequency=mean(f[:,a0]),
                    gain=ratio(fixed[:,a0,0]-risk),normalized=ratio(fixed[:,a0,0]),
                    regret=ratio(risk-fixed[:,:,0].min(1).values)))
            for kind,levels in (("pitch",(1,3,6)),("era",(0,1))):
                for val in levels:
                    keep=tt(data[kind]==val,torch.bool)
                    denom=target[keep,0].sum().item()
                    assert denom>0
                    r=dict(**keyrow,group=kind,level=val,n=int(keep.sum().item()))
                    for reader,design in (("Boundary","MinUpper"),("Gradient","MinUpper"),
                            ("Boundary","Back"),("Gradient","Back"),("NoAnchor","Back"),
                            ("Resolve","Back"),("AKR","Back"),("Trace","Back"),("NoRay","Back")):
                        err=grid[keep,MODEL.index(reader),STRATEGY.index(design),0]
                        r[reader+"_"+design]=err.sum().item()/denom
                    strata.append(r)
            document=dict(grid=grouped(grid),decision=grouped(dec),target=grouped(target),
                frequency=grouped(f),fixed=grouped(fixed))
            ledger[tick+p]=save(thefile(dest/str(slot),tick+p),
                      **{k:b.cpu().numpy()for k,b in document.items()})
            print("complete",slot,p,tick,flush=True)
    meta={}
    for name,rows in (("diagnostics",diagnostics),("actions",layouts),("strata",strata)):
        file=dest/str(slot)/(name+".csv")
        table(file,rows)
        meta[name]=ar.stamp(file)
    ar.put(dest/str(slot)/"manifest.json",dict(seal=key,files=ledger,extras=meta))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,slot,home,seal=sys.argv[1:]
    assert job==OUT
    run(Path(home),Path(job),int(slot),seal)
