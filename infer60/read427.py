"""Masked waveform inverse. Every branch has the same calibrated forward and adjoint."""
from pathlib import Path
import sys,math,numpy as np,torch
from torch.nn import functional as F
from . import conic426 as c,locus425 as a,geo419 as g
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
ROOT="read427a"
LOCK="a17bacaa7918b3411f5ecdd4467c86de9cf0d17336c610da3a58fae3aae09f64"
def load(home):
    p=home/c.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    all=[]
    for i,r in enumerate(ar.get(p)["records"]):
        f=p.parent/f"map{i}.npz"
        assert ar.stamp(f)==r["sha"]
        with np.load(f,allow_pickle=False)as z:all.append([torch.from_numpy(z[k]).cuda()for k in ("idx","coef","h")])
    return tuple(torch.cat(v)for v in zip(*all))
class Model:
    def __init__(self,home,kind):
        self.kind=kind
        if kind==0:
            pack=tuple(torch.cat(v)for v in zip(*[c.get(home,j)for j in range(4)]))
            self.forward=lambda x:a.forward(x,*pack)
            self.back=lambda y:a.adjoint(y,*pack)
        else:
            pack=load(home)
            self.forward=lambda x:c.forward(x,*pack)
            self.back=lambda y:c.adjoint(y,*pack)
        # Empirical spectrum of the modeling error, training domain only.
        if kind>1:
            x,y=g.load(home)
            idx=torch.arange(0,len(x),4,device="cuda")
            t=torch.cat([self.forward(z)for z in x[idx].split(16)])
            residual=torch.fft.rfft(t-y[idx]).abs().square().mean((0,1))
            waveform=torch.fft.rfft(y[idx]).abs().square().mean((0,1))
            def smooth(u):return F.avg_pool1d(u[None,None],11,1,5)[0,0]
            noise=smooth(residual)
            scale=smooth(waveform)
            self.w=(noise+.02*noise.mean()).reciprocal() if kind==2 else (scale+.04*scale.mean()).rsqrt()
            self.w=self.w/self.w.mean()
        def H(x):return self.back(self.filter(self.forward(x))).sum(1)
        self.H=H
        p=torch.randn(3,16384,device="cuda",generator=torch.Generator(device="cuda").manual_seed(3444))
        for _ in range(28):
            f=H(p)
            norm=f.norm(dim=1)
            p=f/norm[:,None]
        self.step=1./(1.15*norm.max())
    def filter(self,y):
        return torch.fft.irfft(torch.fft.rfft(y)*self.w,n=1800)if self.kind>1 else y
    def predict(self,y,steps=(1,4,8,16,32,64,128),shrink=0.):
        back=self.back(self.filter(y))*self.step
        rhs=back.sum(1)
        u=torch.zeros_like(rhs)
        z=u
        for j in range(1,max(steps)+1):
            q=(z+rhs-self.step*self.H(z)-shrink).clamp(0.,1.)
            z=q+(j-1)/(j+2)*(q-u)
            u=q
            if j in steps:yield j,q,back
def run(root,home,i):
    t=tick()
    x,y=g.load(home,"val");x=x.flatten(1)
    model=Model(home,i)
    steps=(1,4,8,16,32,64,128)
    print("operator",i,float(model.step),round(tick()-t,2),flush=True)
    rows=[]
    for alpha in (0.,.0003,.0015):
        out=[]
        for z in y.split(20):
            out.append(torch.stack([v for j,v,b in model.predict(z,steps,alpha)]))
        est=torch.cat(out,1)
        err=(est-x[None]).norm(dim=2)/x.norm(dim=1)
        assert err.isfinite().all()
        for j,s in enumerate(steps):
            p=est[j]
            tableRow=dict(kind=i,shrink=alpha,step=s,error=float(err[j].mean()),mae=float((p-x).abs().mean()),
                middleRows=float((p[:,4096:12288]-x[:,4096:12288]).norm(dim=1).div(x[:,4096:12288].norm(dim=1)).mean()),
                seconds=tick()-t)
            rows.append(tableRow)
        print("line",i,alpha,np.round(err.mean(1).cpu().numpy(),4),round(tick()-t,2),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows,step=float(model.step)))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(4)]
    for i,r in enumerate(rows):
        print(i,min(r["rows"],key=lambda z:z["error"]))
    table(root/"validation.csv",[z for r in rows for z in r["rows"]])
    ar.put(root/"sealed.json",dict(source=LOCK,records=rows))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","sealed.json"],"pack427_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
