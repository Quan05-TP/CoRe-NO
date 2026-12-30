"""Random-data scoring audit. No held-out fields or logged results needed."""
import sys
import numpy as np
import torch
from reach53.budget import configure
from . import book69 as b,reduce69 as gpu,audit69 as cpu,statistics69 as stats


def verification(device):
    configure()
    rng=np.random.default_rng(6977)
    torch.manual_seed(30)
    m=3
    n=4
    t=n*m*6
    field=torch.randn((t,6,len(b.READERS),16),device=device,dtype=torch.double)
    field[:,:,b.READERS.index("OldZero")]=0.
    field[:,:,b.READERS.index("OldNoHistory")]=field[:,:,b.READERS.index("OldScoreField")]
    y=torch.randn((t,16),device=device,dtype=torch.double)
    y[0]=0.
    a=torch.randint(6,(t,len(b.ACTIONS)),device=device)
    a[:,list(b.FIXED)]=torch.arange(6,device=device)
    red,err=gpu.reduce(field,y,a,n,m)
    trial,r,bins=gpu.diagnostics({},field,y,a,err,
        torch.randn((t,6,36),device=device),torch.randn((t,6,3),device=device))
    assert abs(trial["realized"]+trial["overshoot"]+trial["direction"]-trial["potential"])<1.e-8
    assert len(r)==15 and 3<=len(bins)<=30
    f=lambda j:field[:,j].cpu().numpy()
    ref=cpu.direct(f,y.cpu().numpy(),a.cpu().numpy(),np.arange(n)*6*m,m)
    test=cpu.compare(ref,{k:v.cpu().numpy() for k,v in red.items()})
    assert test["points"]==len(b.READERS)*len(b.ACTIONS)+len(b.ALL)
    print("direct",test,flush=True)
    # Exact synthetic repeated initials and fixed group sizes.
    meta={}
    raw={}
    for p in b.PANELS:
        count=b.RUNS[p]
        ids=np.arange(count)
        z=dict(Wave=10,Heat=10,Vortex=1,Reaction=5)[p]
        meta[p]=dict(family=ids//z,initial=ids%5 if p=="Reaction"else ids,group=ids)
        # The matched random decision must be recomputed after resampling.
        fixed=rng.uniform(.2,1.,(8,count,6,2))
        rate=rng.multinomial(20,[1/6]*6,(8,count))
        choice=rng.uniform(.2,1.,(8,count,len(b.ALL),2))
        choice[:,:,b.ALL.index("Matched")]=np.einsum("snak,sa->snk",fixed,rate.mean(1)/20.)
        grid=rng.uniform(.2,1.,(8,count,len(b.READERS),len(b.ACTIONS),2))
        raw[p]=dict(frequency=rate,fixed=fixed,decision=choice,grid=grid,target=rng.uniform(.2,1.,(8,count,2)))
    for scheme in stats.SCHEMES:
        for view in (*stats.VIEWS,"Back"):
            info=stats.evaluate(raw,meta,"time",14,scheme,view,device,16)
            assert len(info["effects"])>0
            assert all(float(row["low"])<=float(row["high"])for row in info["effects"])
            assert bool(info["ranks"])==(scheme=="Trajectory")
            print("statistics",scheme,view,len(info["ranks"]),len(info["effects"]),flush=True)
    # A tie has AUC 1/2 when both outcomes occur.
    z=torch.ones(t,dtype=torch.double,device=device)
    line,_=gpu.calibration(z*.5,torch.arange(t,device=device)%2==0,z,z,z,{})
    assert line[0]["auc"]==.5
    print("score ok",flush=True)


if __name__=="__main__":verification(sys.argv[1]if len(sys.argv)>1 else "cpu")
