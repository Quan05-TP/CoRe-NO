"""Frozen follow-up on fresh clocks with privileged dynamics. No rank claim.

Each batch has unseen initial states and continuous, independent log-uniform
time intervals. Use one fixed Dense layout and no model selection on answers.
"""
from pathlib import Path
import sys, torch, numpy as np
from . import adaptive79 as a, solve79 as sim, oracle79 as o
from . import privileged79 as px, layout74 as l
from .select79 import SIGMA
from .registry import table, SLOTS
from .report import read
from .report69 import archive
from .inspect77 import norm,center
from reach53.budget import configure

BASE=79566000
RANGES=((.26,4.2),(.16,2.))
G=14


@torch.no_grad()
def run(home,i,dest):
    configure()
    assert i in SLOTS and torch.cuda.device_count()==1
    assert "A800" in torch.cuda.get_device_name()
    sim.BASE=BASE
    dev="cuda"
    haddr=l.past(G)[0]
    hold=torch.as_tensor(haddr[:,2]>=21,device=dev)
    assert int(hold.sum())==812
    steps=np.arange(28,85,8)
    offsets=np.stack((0*steps,0*steps,steps),-1)
    addr=np.vstack((haddr,(l.array(G)[None]+offsets[:,None,None]).reshape(-1,3),
                    (l.TARGET[None]+offsets[:,None]).reshape(-1,3)))
    out=[]
    for k,p in enumerate(sim.NAMES):
        lo,hi=np.log(RANGES[k])
        gen=np.random.default_rng(BASE+2000+100*k+i)
        dt=torch.as_tensor(np.exp(gen.uniform(lo,hi,sim.B)),device=dev,dtype=torch.double)
        args=list(sim.initial(i,k,dev))
        mask,modes,shape=o.harmonics(i,k,dev)
        if k==0:
            old=torch.as_tensor(sim.INTERVAL[k],device=dev,dtype=torch.double).repeat_interleave(2).repeat(3)
            args[-1]=args[-1]/old[:,None,None]
        else:
            args[-1]=torch.ones_like(args[-1])
        true_args=list(args)
        true_args[-1]=true_args[-1]*dt[:,None,None]
        z,drift,rel=(sim.zk if k==0 else sim.cattaneo)(true_args)
        assert torch.isfinite(z).all() and float(rel.max())<1.e-9 and float(drift.max())<1.e-9
        data=l.read(z[:,:,16:144,16:144].float(),G)
        del z,true_args
        args[0]=torch.zeros_like(args[0])
        if k==1:args[1]=torch.zeros_like(args[1])
        h=data["history"].double()
        chosen=[a.fit(k,args,mask,modes,shape,j,haddr,h[j],hold)for j in range(sim.B)]
        # Provide only Dense, repeating it across the layout axis. Never
        # read values from either alternative. The fit uses history alone.
        current=torch.cat((data["pilot"],data["extra"][:,:,0]),-1).double()
        values=current[:,:,None].expand(-1,-1,3,-1)
        for j,(fine,first,loss,loss0,count) in enumerate(chosen):
            def estimate(t):
                temp=list(args)
                temp[-1]=temp[-1]*float(t)
                phi,_=o.propagate(k,temp,mask,j)
                M=o.rows(addr,phi,modes)
                M*=shape[j].repeat(2*len(phi))
                H,B,Z=M.split((len(haddr),8*3*75,8*32))
                B=B.reshape(8,3,75,-1)[:,:1].expand(-1,3,-1,-1)
                Z=Z.reshape(8,32,-1)
                Z=center(Z[:,16:]-Z[:,:16])
                return px.reconstruct(H,B,Z,h[j],values[j],SIGMA,False)["wrong_clock"][:,0]
            improved=estimate(fine)
            simple=estimate(first)if first!=fine else improved
            oracle=estimate(dt[j])
            ref=center(data["answer"][j])
            target=float(norm(ref).sum())
            def cost(u):return float(norm(center(u)-ref).sum())
            row=dict(record=p,slot=i,case=j,width=j//6,seed=sim.rng(i,k),dt=float(dt[j]),found=fine,
                     first=first,offset=abs(float(fine)/float(dt[j])-1.),
                     first_offset=abs(float(first)/float(dt[j])-1.),evaluations=count,
                     loss=loss,loss_first=loss0,target=target,cost=cost(improved),first_cost=cost(simple),
                     oracle=cost(oracle),drift=float(drift[j]),rel=float(rel[j]))
            row["reject"]=target if loss>=1. else row["cost"]
            row["first_reject"]=target if loss0>=1. else row["first_cost"]
            assert np.isfinite([v for key,v in row.items()if key!="record"]).all()
            out.append(row)
            print("complete",p,j,flush=True)
    table(dest/f"unit{i}.csv",out)
    print("end",i,flush=True)


def collect(home,dest):
    files=[f"unit{i}.csv"for i in SLOTS]
    data=[r for f in files for r in read(dest/f)]
    assert len(data)==288
    out=[]
    for p in sim.NAMES:
        for b in (-1,0,1,2):
            sub=[r for r in data if r["record"]==p and (b<0 or int(r["width"])==b)]
            assert len(sub)==(144 if b<0 else 48)
            arr=lambda k:np.array([float(r[k])for r in sub])
            err=arr("offset")
            total=arr("target").sum()
            row=dict(record=p,width=b,n=len(sub),median=np.median(err),q90=np.quantile(err,.9),
                   worst=np.max(err),accurate=int((err<.01).sum()),precise=int((err<.001).sum()),
                   error=arr("cost").sum()/total,first_error=arr("first_cost").sum()/total,
                   safe_error=arr("reject").sum()/total,first_safe=arr("first_reject").sum()/total,
                   flagged=int((arr("loss_first")>=1.).sum()),abstain=int((arr("loss")>=1.).sum()),
                   first_miss=int((arr("first_offset")>=.001).sum()),
                   evaluations=arr("evaluations").mean(),oracle=arr("oracle").sum()/total,
                   missed=int(((arr("loss_first")<1.)&(arr("first_offset")>=.001)).sum()),
                   extra=int(((arr("loss_first")>=1.)&(arr("first_offset")<.001)).sum()),
                   check=arr("rel").max())
            assert np.all(arr("loss")<=arr("loss_first")+1.e-15)
            out.append(row)
            print(p,b,*[round(v,7)for v in list(row.values())[2:]])
    table(dest/"summary.csv",out)
    archive(home,dest,files+["summary.csv"],"fresh79_")


if __name__=="__main__":
    job,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job))
    else:run(Path(path),int(slot),Path(job))
