"""New synthetic seeds and direct deletions. This file reads no test archives."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from .subspace63 import (Continue,kernels,MODES,READERS,index,design,GAPS,CORE,
                         norm,center,lift,forms)
from .registry import table


def observations(n,seed,case,g,j):
    rng=np.random.default_rng(seed)
    m=dict(Single=1,Pair=2,Cross=4,Noise=1,Moving=3,Clock=1,SameTwo=2,SameThree=3,SameFive=5)[case]
    k=rng.uniform(.06,1.45,(n,m))
    theta=rng.uniform(-np.pi,np.pi,(n,m))
    f=rng.uniform(.04,2.5,(n,m))
    if case=="Cross" or case.startswith("Same"):f[:]=f[:,:1]
    if case=="Clock":f[:]=np.pi
    phase=rng.uniform(-np.pi,np.pi,(n,m))
    amp=rng.normal(size=(n,m))
    offset=rng.normal(size=(n,1))
    def field(x,t):
        phi=(k*np.cos(theta))[:,:,None]*(x[:,0]+.5)+(k*np.sin(theta))[:,:,None]*(x[:,1]+.5)
        corr=.22*np.sin(phi)*t if case=="Moving" else 0.
        return (amp[:,:,None]*np.cos(phi-t*f[:,:,None]+phase[:,:,None]+corr)).sum(1)+offset
    plan=design(g)[j]
    p=field(plan,plan[:,2])
    y=field(np.asarray(CORE),0)-field(np.asarray(CORE),-1)
    if case=="Noise":p+=rng.normal(size=p.shape)*.07
    return p.astype("f"),y


def held(xy):
    cov=kernels(xy)
    n=len(xy)
    diag=np.array([a[-1] for a in MODES])
    raw=cov[:,:n,:n]+diag[:,None,None]*np.eye(n)
    pre=forms(xy)
    loo=pre["validation"]
    face=np.argmax(np.stack((-xy[:,0],-xy[:,1],xy[:,0],xy[:,1]),1),1)
    # Independent constrained solve with its own constant, and no use
    # of the full-precision identity employed at deployment.
    peak=0.
    for k in range(4):
        left=face!=k
        right=~left
        u=int(left.sum())
        mat=np.ones((len(raw),u+1,u+1))
        mat[:,:u,:u]=raw[:,left][:,:,left]
        mat[:,u,u]=0.
        a=np.ones((len(raw),u+1,n-u))
        a[:,:u]=raw[:,left][:,:,right]
        z=np.linalg.solve(mat,a)[:,:u].transpose(0,2,1)
        check=loo[:,right][:,:,left]
        residual=np.max(abs(z+check))
        peak=max(peak,residual)
        np.testing.assert_allclose(z,-check,rtol=8.e-4,atol=3.e-4)
    return peak


@torch.no_grad()
def run(place,device="cpu"):
    configure()
    rows=[]
    for g in GAPS:
        op=Continue(g,device,multiple=False)
        def tt(z):return torch.tensor(z,device=device,dtype=torch.double)
        for j in range(6):
            _,xy=index(design(g)[j])
            error=held(xy)
            for axis in (0,1):
                a,b=np.where(xy[:,None,1-axis]==xy[None,:,1-axis])
                step=np.gcd.reduce(abs(xy[a,axis]-xy[b,axis]).astype(int))
                if g==14:assert step==1,(g,j,axis,step)
            for case in ("Single","Pair","Cross","Noise","Moving","Clock"):
                p,y=observations(512,63000341+g*119+j,case,g,j)
                target=center(tt(y))
                x=tt(p)
                base=torch.zeros_like(target)
                a,tags=op.adjust(x,base,j)
                assert torch.isfinite(a).all() and torch.isfinite(tags).all()
                v,stats=op.decide(x[:,:27])
                assert torch.isfinite(stats).all()
                resolution=norm(target).sum()
                per=norm(center(a.double())-target[:,None]).sum(0)/resolution
                for k,name in enumerate(READERS):
                    if name in ("SparseOnly","WaveSet"):continue
                    rows.append(dict(case=case,gap=g,placement=j,reader=name,n=len(x),
                        risk=per[k].item(),carrier=float(tags[:,13].mean()),
                        recurrence=float(tags[:,0].mean()),held=error,
                        change=float(tags[:,9].mean())))
                if case=="Single":
                    # A positive control for the branch and discrete alias search.
                    assert float(per[READERS.index("PlaneWave")])<.03,(g,j,float(per[READERS.index("PlaneWave")]))
                if case=="Clock":assert tags[:,13].amax()<.01
                if case=="Pair":
                    q,extra=op.adjust(-2.*x,base,j)
                    torch.testing.assert_close(q,-2.*a,rtol=3.e-4,atol=2.e-5)
                    z,new=op.decide(-2.*x[:,:27])
                    ratio=tt([4.,4.,4.,1.,4.,4.])
                    torch.testing.assert_close(new,ratio[None,:,None]*stats,atol=1.e-9,rtol=1.e-8)
                    assert torch.equal(v,z)
            p=tt(np.zeros((4,75)))
            np.testing.assert_array_equal(op.adjust(p,p[:,:16],j)[0].cpu(),0.)
            print("tested",g,j,round(error,8),flush=True)
    table(Path(place)/"transfer.csv",rows)
    for case in dict.fromkeys(r["case"] for r in rows):
        for name in ("Continuation","NoCarrier","PlaneWave"):
            chosen=[x for x in rows if x["reader"]==name and x["case"]==case and x["gap"]==14]
            print(case,name,round(np.mean([r["risk"]for r in chosen]),6),
                round(np.mean([r["carrier"]for r in chosen]),5),flush=True)
    print("end",flush=True)


if __name__=="__main__":run(*sys.argv[1:])
