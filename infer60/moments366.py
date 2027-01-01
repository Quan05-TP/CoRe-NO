"""Unpaired calibration with received power, waveform correlations and a common source moment."""
from pathlib import Path
import sys,math
import numpy as np
import torch
from torch.nn import functional as F
from . import sound363 as w,learn364 as a,verify365 as v
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="moments366a"
# Compare the effect of matching the mean and second moment under two starting laws.
JOBS=[(m,k)for k in ("moments","restart")for m in range(3)]+[(0,"continue"),(2,"continue")]
STAGES=[(8,100,.052,4),(16,125,.035,3),(32,140,.024,2),(64,145,.015,1),(128,160,.008,1)]
class Metric:
    def __init__(self,x,y,k):
        self.k=k
        self.avg=x.mean(0,keepdim=True)
        self.mu=y.mean(0,keepdim=True)
        self.d=F.avg_pool2d(y.square().mean(0).reshape(1,1,128,128),9,1,4,count_include_pad=False).sqrt()
        self.d=self.d.clamp_min(.2*self.d.mean()).flatten()
        self.target=self.shrink(y)
        self.mean=self.target.mean(0,keepdim=True)
        self.v=self.target.square().mean(0)
        self.norm=self.v.square().sum()
        self.norm2=(self.target@self.target.T).square().mean().clamp_min(1e-10)
        self.mt=self.mean.square().sum().clamp_min(1.e-8)
    def shrink(self,q):
        q=q/self.d
        if self.k==1:return q
        n=128//self.k*self.k
        return F.avg_pool2d(q.reshape(-1,1,128,128)[:,:,:n,:n],self.k,self.k).flatten(1)
    def loss(self,p,anchor):
        batch=len(p)-1
        t=self.shrink(p)
        m=t[:1];z=t[1:]
        # Differentiate at the current batch with the covariance discrepancy
        # frozen on an independent, periodically refreshed set of waveforms.
        u=self.shrink(anchor)
        scale=1./len(u)
        inner=(z@u.T).square().sum(1)*scale
        cross=(z@self.target.T).square().sum(1)/len(self.target)
        diag=u.square().mean(0)-self.v
        frame=((z.square()*diag).sum(1)).mean()/self.norm
        corr=(inner-cross).mean()/self.norm2
        shift=(m-self.mean).square().sum()/self.mt
        return .08*shift+.7*frame+corr
    def diagnose(self,p):
        z=self.shrink(p)
        c1=(z@z.T).square().mean()
        c2=(z@self.target.T).square().mean()
        v=(z.square().mean(0)-self.v).square().sum()/self.norm
        return float((z.mean(0)-self.mean).square().sum()/self.mt),float(v),float((c1-2*c2+self.norm2)/self.norm2)
def gen(n,g,x):
    # Gaussian linear combinations are unbiased for the empirical uncentered second moment.
    return (torch.randn(n,len(x),generator=g,device="cuda")@x)/math.sqrt(len(x))
def fit(root,home,i):
    t=w.warm()
    m,mode=JOBS[i]
    c,rec=v.speed(home,m)
    if mode=="restart":c=torch.full_like(c,float(rec["c0"]))
    U=a.basis(home,m)
    y=w.training(home,m)
    x=w.exemplars(home,m)
    rng=torch.Generator(device="cuda").manual_seed(82841)
    wave=w.Wave()
    probes=gen(160,rng,x)
    probe2=gen(192,rng,x)
    rows=[]
    def sim(p,c):
        return torch.cat([wave.forward(z,w.coefficient(c))[0]for z in p.split(96)])
    for j,(sz,n,lr,k) in enumerate(STAGES):
        if mode!="restart":sz=max(64,sz)
        z=a.shortwave(a.invmap(c),sz).detach().requires_grad_(True)
        opt=torch.optim.Adam([z],lr=lr if mode=="restart"else lr*.48)
        metric=Metric(x,y,k)
        for it in range(n):
            coef=a.vmap(z)
            alpha=w.coefficient(coef)
            if it%9==0:anchor=sim(gen(192,rng,x),coef.detach())
            px=torch.cat([metric.avg,gen(12,rng,x),a.draw(8,rng,j,"iid",None)])
            p,tape=wave.forward(px,alpha.detach(),True)
            pr=p[:13].detach().requires_grad_(True)
            r=metric.loss(pr,anchor)
            d=torch.autograd.grad(r,pr)[0]
            entry,dr=a.energy(p[13:],U)
            wt=(.5,1.,2.,5.,8.)[j]
            grad=torch.cat([d if mode!="continue"else torch.zeros_like(d),dr*wt])
            _,dc=wave.adjoint(grad,alpha.detach(),tape)
            del tape
            opt.zero_grad(set_to_none=True)
            tv=sum(torch.diff(z,dim=q).square().mean()for q in (2,3))
            ((alpha*dc).sum()+.0004*tv).backward()
            opt.param_groups[0]["lr"]=(lr if mode=="restart"else lr*.48)*(.1+.9*.5*(1+math.cos(math.pi*it/n)))
            opt.step()
        c=a.vmap(z).detach()
        x1=sim(probes,c)
        first,power,cov=metric.diagnose(x1)
        err=float(a.energy(sim(probe2,c),U)[0])
        assert math.isfinite(err)
        rows.append(dict(method=mode,m=m,stage=j,extent=sz,steps=n,pool=k,mean=first,power=power,
                    cov=cov,leak=err,speed=float(c.mean()),spread=float(c.std()),seconds=tick()-t))
        print(i,j,*[round(h,5)for h in (first,power,cov,err)],round(tick()-t,2),flush=True)
    f=root/f"speed{i}.npz"
    tag=save(f,c=c.cpu().numpy())
    ar.put(root/f"result{i}.json",dict(slot=i,m=m,method=mode,stages=rows,sha=tag,path=f.name))
    print("end",i,round(tick()-t,1),flush=True)
def summary(root,home):
    rows=[];items=[]
    for i,(m,k)in enumerate(JOBS):
        d=ar.get(root/f"result{i}.json")
        assert (d["slot"],d["m"],d["method"])==(i,m,k)
        assert ar.stamp(root/d["path"])==d["sha"]
        rows+=d["stages"]
        items.append(dict(m=m,method=k,path=d["path"],sha=d["sha"]))
        print(i,m,k,*[round(rows[-1][q],6)for q in ("mean","power","cov","leak","seconds")])
    table(root/"stages.csv",rows)
    ar.put(root/"sealed.json",dict(source=v.LOCK,items=items,run=ar.stamp(root/"stages.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["stages.csv","sealed.json"],"pack366_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
