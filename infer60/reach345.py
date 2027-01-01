"""H345. Post-hoc attainable set of a learned readout. Oracle diagnostics only."""
import sys,torch,numpy as np
from pathlib import Path
from . import score343 as z
from .registry import ar,table
from .report69 import archive
b=z.b
a=b.a
STAGE="reach345a"
LOCK="e96665d9a59eb0c7e60e878be691306807deac23d32150c9004e5a614d071e93"
D=torch.double
C=a.C
def norm(x):return x.norm(dim=-1).clamp_min(1.e-30)
def simplex(v):
    p=v.sort(1,descending=True).values
    j=torch.arange(1,p.size(1)+1,device=v.device,dtype=v.dtype)
    threshold=((p.cumsum(1)-1.)/j[None]).amax(1,True)
    return (v-threshold).clamp_min(0.)

def oracle(A,G,y):
    # Solve min ||y - A^T w - G^T v|| over a simplex times a box.
    # Inexact primal and dual iterates give unconditional brackets.
    n,c,t=A.shape
    assert t==16
    B=torch.cat([A,G],1)
    scale=norm(y)
    def support(u):
        p=(B@u[...,None]).squeeze(-1)
        return p[:,:c].amax(1)+p[:,c:].abs().sum(1)
    def lb(d):
        u=d/norm(d)[:,None]
        return ((u*y).sum(-1)-support(u)).clamp_min(0.)
    def project(x):
        return torch.cat([simplex(x[:,:c]),x[:,c:].clamp(-1.,1.)],1)
    L=torch.linalg.eigvalsh(B.mT@B)[:,-1].clamp_min(1.e-40)
    w=B.new_zeros((n,B.shape[1]))
    w[:,a.R]=1.
    x=w
    high=scale.clone()
    low=lb(y)
    # Best bound from a distinct admissible primal or dual point.
    for m in range(640):
        residual=y-(x[:,None,:]@B)[:,0]
        prom=project(x+(B@residual[...,None]).squeeze(-1)/L[:,None])
        x=prom+(float(m)/(m+3.))*(prom-w)
        w=prom
        if m%16==15:
            err=y-(w[:,None,:]@B)[:,0]
            high=torch.minimum(high,norm(err))
            low=torch.maximum(low,lb(err))
    assert (w[:,:c].sum(1)-1.).abs().max()<1.e-10 and (w[:,c:].abs()<=1.).all()
    assert (low-high<=1.e-9*scale+1.e-17).all()
    return low,high


def bounds(p,s,y):
    base=p[:,a.R]
    e=y-base
    d=p-base[:,None]
    dc=C(d)
    delta=C(e)
    ns=norm(delta)
    level=e.sum(1)/4.
    cst=d.sum(2)/4.
    _,_,_,R,coef,guard,sign=b.pack(p.new_zeros(len(y),1),p,s)
    # Evaluate analytic double precision limits, independently of b.pack.
    V=dc/(a.n(dc)+.04*s[:,:1])[...,None]
    T=torch.linalg.solve(V.mT@V+.30*torch.eye(16,device=p.device,dtype=D),V.mT).mT
    lev=(V@T.mT).diagonal(dim1=-2,dim2=-1).clamp(0.,1.)
    m=(a.n(dc)/s[:,:1]).clamp_max(20.)
    G=2.*s[:,:1,None]*C(T)*(lev.sqrt()*m/(m+.1))[...,None]
    torch.testing.assert_close(T,R.double(),atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(lev,guard.double(),atol=1.e-6,rtol=1.e-6)
    H=2.*s[:,1]*(cst.abs()/(cst.abs()+.04*s[:,1:])).mean(-1)
    assert torch.isfinite(H).all()
    # Signed residual at a convex center, orthogonal shape and mean budgets.
    def lower(a1):
        return torch.maximum(cst.amin(1)-level-a1,level-cst.amax(1)-a1).clamp_min(0.)
    out=[]
    for mode,Q,M in [("mixture",G[:,:0],0.),("directional",G,H),("wide",4.*G,4.*H)]:
        lo,hi=oracle(dc,Q,delta)
        raw=norm(e)
        m0=lower(M)
        den=ns.sum().clamp_min(1.e-22)
        out.append(dict(mode=mode,n=len(y),lower=float(lo.sum()/den),upper=float(hi.sum()/den),
                    hit=float((m0==0.).double().mean()),level=float(m0.sum()/level.abs().sum().clamp_min(1.e-22)),
                    rawlow=float(torch.hypot(lo,m0).sum()/raw.sum()),rawhigh=float(torch.hypot(hi,m0).sum()/raw.sum()),
                    delta=float((lo>.5*ns).double().mean()),norm=float(den/norm(C(y)).sum()),
                    mix=float(torch.hypot(ns,m0).sum()/norm(y).sum())))
    return out


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    assert ar.stamp(home/z.STAGE/"sealed.json")==LOCK
    spec=a.fetch(home)
    def block(pi,yi):
        x,p,s=a.features(*pi[:6])
        return p.flatten(0,1),s.flatten(0,1),yi.flatten(0,1)
    rows=[]
    k,ic,law=z.JOBS[i]
    for j,kind in enumerate(a.TEST):
        data=a.read(home,spec,i,j+10)
        name=f"vault_{i}_{j}.npz"
        y=a.gpu(ar.load(home/a.w.STAGE/name,spec[a.w.STAGE][name])["Y"])
        for item in bounds(*block(data,y)):rows.append(dict(task=kind,panel=k,basis=ic,law=law,**item))
    if i<2:
        for item in bounds(*block(a.public(home,i),z.s.truth(home,i))):
            rows.append(dict(task="public",panel=z.s.PANELS[i],basis="release",law="release",**item))
    ar.put(root/f"{i}.json",dict(rows=rows,source=LOCK))
    print("end",i,flush=True)


def seal(root,home):
    import pandas as pd
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    assert all(d["source"]==LOCK for d in data)
    rows=[t for d in data for t in d["rows"]]
    table(root/"bounds.csv",rows)
    d=pd.DataFrame(rows)
    a1=d.groupby(["task","mode"]).mean(numeric_only=True).reset_index()
    table(root/"group.csv",a1.to_dict(orient="records"))
    print(d[d.task=="public"][["panel","mode","lower","upper","hit","level","rawlow","rawhigh","delta"]].round(6).to_string(index=False))
    print("gaps",float((d.upper-d.lower).max()))
    ar.put(root/"sealed.json",dict(source=LOCK,sha=ar.stamp(root/"bounds.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["bounds.csv","group.csv","sealed.json"],"pack345_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
