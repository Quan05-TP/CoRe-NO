"""Interior wave inverse. Box and shrinkage priors under learned spectral visibility."""
from pathlib import Path
import sys,time,math
import torch
import numpy as np
from .registry import ar,save,table
from .linear348 import load,warm,resize,right,reduce,expand,filt,error,spec,STAGE as FACT
from .report69 import archive
LOCK="1244a608cbe21a122e3e588e11432b3ceb51f592ac031d75da70db6d9c03d653"
ROOT="project349a"
def factor(home,m,key):
    f=home/FACT/"factors.json"
    assert ar.stamp(f)==LOCK
    tag=ar.get(f)["slots"][m]["files"][key]
    src=f.parent/f"{key}{m}.npz"
    assert ar.stamp(src)==tag
    with np.load(src,allow_pickle=False)as z:return torch.from_numpy(z["data"]).cuda()

def frame(home,m):
    return tuple(factor(home,m,k)for k in ("B","Q","ev"))

class View:
    # A metric-whitened projection step. Treat the two spatial axes separately.
    def __init__(self,pack,r=1e-12):
        B,Q,l=pack
        scale=filt(l,r)
        self.G=((Q*(l*scale))@Q.T).float()
        self.B=B
        self.Q=Q
        self.s=scale
        self.l=l
        self.R=resize()
        self.D=right(self.R)
        self.Rf=self.R.float()
        self.Df=self.D.float()
        # Symmetric gradient step for a squared loss in whitened measurement space.
        self.eta=1./torch.linalg.matrix_norm(self.R,ord=2).item()**4
    def measure(self,v):
        return ((v.double()@self.B.T@self.Q*self.s)@self.Q.T).float()
    def latent(self,z):return reduce(z,self.Rf)
    def back(self,q,gradient):
        if gradient:return expand(q,self.Rf.T)*self.eta
        return expand(q,self.Df)
    def correct(self,p,u,gradient=False):
        return p+self.back(u-self.latent(p)@self.G,gradient)
    def energy(self,p,u):return (self.latent(p)@self.G-u).norm(dim=1)/u.norm(dim=1).clamp_min(1e-9)
    def variance(self):return (1-self.G.diag()).reshape(64,64)
def prox(view,u,gradient,alpha,steps=(1,4,16,64),accelerate=True):
    p=torch.zeros(len(u),16384,dtype=u.dtype,device=u.device)
    z=p
    for j in range(1,max(steps)+1):
        f=(view.correct(z,u,gradient)-alpha).clamp(0,1)
        z=f+((j-1)/(j+2))*(f-p) if accelerate else f
        p=f
        if j in steps:yield j,p
def quantify(m,kind,r,step,a,p,y,u,v):
    return dict(m=m,approach=kind,regularizer=r,step=step,alpha=a,
                consistency=v.energy(p,u).mean().item(),**error(p,y))
def run(home,m,side):
    t=time.perf_counter()
    B,Q,l=frame(home,m)
    a,b=(load(home,m,"dev",k)for k in "xy")
    pack=B,Q,l
    rows=[]
    for r in (1e-10,1e-12,1e-13,1e-14):
        v=View(pack,r)
        u=v.measure(a)
        for alpha in ((.0,.002,.01)if side==0 else (.0,.001,.005)):
            for j,p in prox(v,u,bool(side),alpha):
                rows.append(quantify(m,("oblique","gradient")[side],r,j,alpha,p,b,u,v))
    print("best",min(rows,key=lambda d:d["mean"]),flush=True)
    return dict(results=rows,elapsed=time.perf_counter()-t)
def stability(home,side):
    rows=[]
    for m in range(3):
        B,Q,l=frame(home,m)
        a,b=(load(home,m,"dev",k)for k in "xy")
        t=reduce(b.double(),resize())
        y=t@B
        # White perturbations vs independent residuals drawn from other validation sources.
        gen=torch.Generator(device="cuda").manual_seed(7491)
        delta=torch.randn(y.shape,generator=gen,device=y.device,dtype=y.dtype) if side==0 else (a-y).roll(1,0)
        delta=delta/delta.norm(dim=1,keepdim=True).clamp_min(1e-20)*y.norm(dim=1,keepdim=True)
        clean=y@B.T@Q
        noisy=delta@B.T@Q
        for level in (0.,1e-6,1e-4,1e-2):
            z=clean+level*noisy
            for r in (1e-6,1e-8,1e-10,1e-12,1e-14):
                pred=(z*filt(l,r))@Q.T
                rows.append(dict(m=m,noise=("white","permuted")[side],level=level,r=r,**error(pred,t)))
    return dict(robust=rows)

def summary(root,home):
    docs=[ar.get(root/f"slot{i}.json")for i in range(8)]
    rows=[r for d in docs[:6]for r in d["results"]]
    table(root/"iterations.csv",rows)
    top=[min((r for r in rows if r["m"]==m and r["approach"]==a),key=lambda r:r["mean"])for m in range(3)for a in ("gradient","oblique")]
    table(root/"selected.csv",top)
    table(root/"stability.csv",[r for d in docs[6:]for r in d["robust"]])
    print((root/"selected.csv").read_text())
    print("seconds",[round(d["elapsed"],3)for d in docs[:6]])
    archive(home,root,["iterations.csv","selected.csv","stability.csv"],"pack349_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:
        tic=warm()
        i=int(job)
        out=run(home,i%3,i//3)if i<6 else stability(home,i-6)
        ar.put(root/f"slot{i}.json",out)
        print("end",i,time.perf_counter()-tic,flush=True)
