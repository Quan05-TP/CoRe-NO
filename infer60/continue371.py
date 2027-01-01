"""Fit hidden initial sources on calibration records only, with periodically refreshed wave matrices."""
import sys,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from . import sound363 as w,learn364 as a,test369 as v,moments366 as b
from .mesh303 import tick
from .registry import ar,table,save
from .report69 import archive
ROOT="continue371a"
LOCK="d4299b5c6499c7918092f981bd3718517ed7803ab91f0409a7177eceaa6b37a2"
# Variable projection, matched distribution-only continuation, unconstrained inner source.
JOBS=[(j,"precond")for j in range(3)]+[(1,"residual")]+[(j,"residual")for j in (0,2)]+[(j,"signed")for j in (0,2)]
class Geometry:
    def __init__(self,y):
        d=y.square().mean(0).reshape(1,1,128,128)
        self.std=F.avg_pool2d(d,9,1,4,count_include_pad=False).sqrt().flatten()
        self.std=(self.std/self.std.mean()).clamp(.23,4.)
    def refresh(self,B,rate):
        C=B/self.std.double()
        l,Q=w.spec(C@C.T)
        self.C=C.float().contiguous()
        self.s=float(l[-1]*rate)
        self.D=((Q/(l+self.s))@Q.T).float().contiguous()
        self.G=((Q*(l/(l+self.s)))@Q.T).float().contiguous()
        self.U=(C.T@self.D.double()).float().contiguous()
    def solve(self,y,penalty,linear):
        u=(y/self.std)@self.U
        if linear:return u
        p=torch.zeros_like(u)
        z=p
        for k in range(64):
            q=z+u-z@self.G
            new=(q-penalty).clamp(0.,1.)
            z=new+(k/(k+3.))*(new-p)
            p=new
        return p
    def weight(self,r):
        return r-((r@self.C.T)@self.D)@self.C
    def gradient(self,error):
        r=error/self.std
        z=self.weight(r)/self.s
        h=(r*z).sum(1)
        assert torch.isfinite(h).all()
        return h,2*(z/self.std)/len(r)
def fit(root,home,i):
    t=w.warm()
    wave=w.Wave()
    m,mode=JOBS[i]
    assert ar.stamp(home/v.ROOT/"sealed.json")==LOCK
    c,rec=v.speed(home,m)
    assert rec["m"]==m and rec["method"]=="profile"
    prior=w.exemplars(home,m)
    y=w.training(home,m)
    U=a.basis(home,m)
    g=torch.Generator(device="cuda").manual_seed(349861)
    fixed=b.gen(96,g,prior)
    geo=Geometry(y)
    log=[]
    def sim(x,c):
        return torch.cat([wave.forward(h,w.coefficient(c))[0]for h in x.split(96)])
    # Each iteration sees a fresh subset of the calibration records.
    # Hold the independently estimated inverse and metric fixed between refreshes.
    for stage,(sz,lr,r,reg) in enumerate(((40,.003,.004,.004),(64,.0025,.0015,.003),(96,.0018,.0008,.002),
               (128,.0015,.00045,.0015),(128,.001,.0002,.001),(128,.0007,.0001,.0007))):
        metric=b.Metric(prior,y,(2,1,1,1,1,1)[stage])
        p=a.shortwave(a.invmap(c),sz).detach().requires_grad_(True)
        opt=torch.optim.Adam([p],lr=lr)
        for it in range(320):
            coef=a.vmap(p)
            alpha=w.coefficient(coef)
            if it%64==0:
                geo.refresh(v.operator(wave,coef.detach()),r)
            if it%10==0:anchor=sim(b.gen(192,g,prior),coef.detach())
            idx=torch.randint(len(y),(16,),generator=g,device="cuda")
            z=y[idx]
            pseudo=geo.solve(z,reg,mode=="signed")
            probes=a.draw(8,g,min(stage,4),"iid",None)
            px=torch.cat([pseudo,metric.avg,b.gen(8,g,prior),probes])
            field,history=wave.forward(px,alpha.detach(),True)
            h,d=geo.gradient(field[:16]-z)
            if mode=="residual":d=2.*(field[:16]-z)/(geo.std.square()*len(z))
            d=d/(z.square().sum(1).mean().clamp_min(1.e-6))
            m1=field[16:25].detach().requires_grad_(True)
            cost=metric.loss(m1,anchor)
            d1=torch.autograd.grad(cost,m1)[0]
            leak,d2=a.energy(field[25:],U)
            # Approximate block descent. No exact envelope theorem is assumed.
            gp=200. if mode=="residual"else 50.
            grad=torch.cat([gp*d,d1*.4,2.*d2])
            _,dc=wave.adjoint(grad,alpha.detach(),history)
            del history
            tv=sum(torch.diff(p,dim=q).square().mean()for q in (2,3))
            opt.zero_grad(set_to_none=True)
            ((alpha*dc).sum()+tv*.0002).backward()
            opt.param_groups[0]["lr"]=lr*(.2+.4*(1.+math.cos(math.pi*it/320)))
            opt.step()
        c=a.vmap(p).detach()
        u=sim(fixed,c)
        avg=float(a.energy(u,U)[0])
        assert math.isfinite(avg)
        log.append(dict(slot=i,m=m,method=mode,stage=stage,steps=320,grid=sz,rate=r,cut=reg,
            leakage=avg,last_residual=float((field[:16]-z).norm()/z.norm()),
            speed=float(c.mean()),spread=float(c.std()),seconds=tick()-t))
        print("stage",i,stage,round(avg,7),round(log[-1]["last_residual"],4),round(tick()-t,1),flush=True)
    f=root/f"speed{i}.npz"
    tag=save(f,c=c.cpu().numpy())
    ar.put(root/f"result{i}.json",dict(slot=i,m=m,method=mode,stages=log,sha=tag,path=f.name))
    print("end",i,round(tick()-t,1),flush=True)
def summary(root,home):
    rows=[];items=[]
    for i,(m,k)in enumerate(JOBS):
        d=ar.get(root/f"result{i}.json")
        assert (d["slot"],d["m"],d["method"])==(i,m,k)
        assert ar.stamp(root/d["path"])==d["sha"]
        rows+=d["stages"]
        items.append(dict(m=m,method=k,path=d["path"],sha=d["sha"]))
        print(i,m,k,*[round(rows[-1][q],6)for q in ("leakage","last_residual","seconds")])
    table(root/"stages.csv",rows)
    ar.put(root/"sealed.json",dict(source=LOCK,items=items,run=ar.stamp(root/"stages.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["stages.csv","sealed.json"],"pack371_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
