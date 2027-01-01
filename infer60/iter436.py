"""Calibrated full-history Vessel decoder and validation controls. All data stays on GPFS."""
from pathlib import Path
import sys,math,numpy as np,torch
import torch.nn.functional as F
from . import geo434 as g,locus435 as a
from .mesh303 import tick
from .registry import ar,table,save
from .report69 import archive
ROOT="iter436a"
def load(home,level=64):
    p=home/a.ROOT/"sealed.json"
    src=ar.get(p)
    assert src["geometry"]==ar.stamp(home/g.ROOT/"sealed.json")
    data=[]
    for i,r in enumerate(src["records"]):
        f=p.parent/f"map{i}.npz"
        assert ar.stamp(f)==r["sha"]
        keys=["delay","gain","kernel"]
        with np.load(f,allow_pickle=False)as z:data.append([torch.from_numpy(z[k+str(level)]).cuda()for k in keys])
    return tuple(torch.cat(x)for x in zip(*data))
class Map:
    def __init__(self,home,kind=0):
        self.kind=kind
        self.d,self.a,self.h=load(home)
        self.pack=(self.d,self.a,self.h)
        self.w=None
        self.adapt(home)
    def forward(self,x):return a.forward(x,*self.pack)
    def back(self,y):return a.adjoint(y,*self.pack)
    def filter(self,y):
        if self.w is None:return y
        return torch.fft.irfft(torch.fft.rfft(y)*self.w,n=1800)
    def adapt(self,home):
        if self.kind:
            x,y=g.load(home)
            y=y[::3];x=x[::3]
            z=torch.cat([self.forward(q)for q in x.split(20)])
            def psd(v):
                t=torch.fft.rfft(v).abs().square().mean(0)
                return F.avg_pool1d(t[:,None],9,1,4)[:,0]
            e=psd(z-y)
            u=psd(y)
            # Variant 1 reduces frequencies dominated by unknown modeling errors,
            # 2-4 estimate absolute noise power and undo spectral coloring.
            if self.kind==1:w=(u/(e+.0002*e.mean())).clamp(.25,200.)
            elif self.kind==2:w=(e+.02*e.mean()).reciprocal()
            elif self.kind==3:w=(e+.2*e.mean()).rsqrt()
            elif self.kind==4:w=(u+.05*u.mean()).rsqrt()
            elif self.kind==5:w=(u+.04*u.mean()).reciprocal()
            elif self.kind==6:w=(u/(e+.01*e.mean())).clamp(.01,300.).sqrt()
            elif self.kind==7:w=(u/(u+4*e+.0001*u.mean()))/(e+.05*e.mean())
            else:raise ValueError(self.kind)
            self.w=w/w.mean()
        self.power()
    def power(self):
        p=torch.randn(3,16384,device="cuda",generator=torch.Generator(device="cuda").manual_seed(3444))
        for _ in range(36):
            v=self.H(p)
            norm=v.norm(dim=1)
            p=v/norm[:,None]
        self.step=1./(1.15*norm.max())
    def H(self,x):return self.back(self.filter(self.forward(x))).sum(1)
    def rhs(self,y):return self.back(self.filter(y))*self.step
    def solve(self,y,steps,alpha=.0003):
        back=self.rhs(y)
        target=back.sum(1)
        u=torch.zeros_like(target)
        z=u
        for j in range(1,max(steps)+1):
            v=(z+target-self.step*self.H(z)-alpha).clamp(0.,1.)
            z=v+(j-1)/(j+2)*(v-u)
            u=v
            if j in steps:yield j,v,back
def criterion(u,x):
    err=u-x
    return (err.norm(dim=-1)/x.norm(dim=-1)).mean(-1)
def run(root,home,i):
    t=tick()
    torch.backends.cuda.matmul.allow_tf32=False
    x,y=g.load(home,"val")
    x=x.flatten(1)
    model=Map(home,i)
    steps=(32,64,128,256,448,768,1152)
    print("op",i,round(float(model.step),7),round(tick()-t,2),flush=True)
    rows=[]
    for alpha in (0.,.00003,.00012,.0003,.00065):
        est=torch.cat([torch.stack([v for j,v,b in model.solve(q,steps,alpha)])for q in y.split(24)],1)
        error=criterion(est,x)
        assert torch.isfinite(error).all()
        for j,step in enumerate(steps):
            rows.append(dict(kind=i,alpha=alpha,iterations=step,rel=float(error[j]),mae=float((est[j]-x).abs().mean()),
                norm=float(model.step),seconds=tick()-t))
        print("path",i,alpha,np.round(error.cpu().numpy(),5),round(tick()-t,2),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[]
    for i in range(8):
        r=ar.get(root/f"r{i}.json")["rows"]
        rows+=r
        k=min(r,key=lambda q:q["rel"])
        print("best",i,k["alpha"],k["iterations"],round(k["rel"],6),round(k["seconds"],2))
    table(root/"validation.csv",rows)
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/a.ROOT/"sealed.json"),scores=ar.stamp(root/"validation.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","sealed.json"],"pack436_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
