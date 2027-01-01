"""Joint inverse in the signal band. Dense FP64 resolvents on each A800."""
from pathlib import Path
import sys,math,numpy as np,torch
from . import geo434 as g,locus435 as a,smooth437 as s
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
ROOT="resolvent438a"
REG=(.002,.012,.06,.25)
SHRINK=(0.,.0005,.002,.006,.018)
ITER=(4,12,32,72,144)
def bank(home,kind):
    f=home/s.ROOT/"sealed.json"
    assert ar.get(f)["source"]==ar.stamp(home/a.ROOT/"sealed.json")
    mats=[]
    for j,sha in enumerate(ar.get(f)["files"]):
        path=f.parent/f"channel{j}.npz"
        assert ar.stamp(path)==sha
        with np.load(path,allow_pickle=False)as bag:mats.append(torch.from_numpy(bag[kind]).cuda())
    return torch.cat(mats,0)
def features(y):return s.spectral(y).flatten(1)
class Joint:
    def __init__(self,home,kind,mode,make_gram=True):
        torch.backends.cuda.matmul.allow_tf32=False
        X,Y=g.load(home)
        self.kind=kind;self.mode=mode
        M=bank(home,kind)
        target=features(Y)
        R=target-X.flatten(1)@M.T
        self.bias=R.mean(0)
        E=R-self.bias
        # Pool real and imaginary parts and smooth the error power locally.
        v=E.square().mean(0).view(32,s.NF,2).mean(2)
        q=torch.nn.functional.avg_pool1d(v[:,None],5,1,2,count_include_pad=False)[:,0]
        q=q[...,None].expand(-1,-1,2).flatten()
        w=torch.ones_like(q)
        if mode in (1,2,3,4):
            w=(q+.06*q.mean()).reciprocal()
            if mode==2:w=w.sqrt()
        if mode==5:w=(q+.5*q.mean()).reciprocal()
        self.scale=w.sqrt()
        self.basis=None
        self.nspikes=0
        if mode in (3,4):
            # Training residuals are not independent Gaussian noise. Treat the random
            # matrix threshold as a heuristic and compare against diagonal precision.
            z=(E*self.scale)/math.sqrt(len(E))
            gram=z@z.T
            l,U=torch.linalg.eigh(gram.double())
            gamma=z.shape[1]/len(z)
            sel=l>(1.+math.sqrt(gamma))**2
            k=int(sel.sum())
            self.nspikes=k
            if k:
                l=l[sel]
                tmp=l-1.-gamma
                a0=(tmp+(tmp.square()-4*gamma).clamp_min(0.).sqrt())*.5
                shrink=(a0-gamma/a0)/(1.+gamma/a0)
                proj=(z.T@U[:,sel].float())/l.sqrt().float()[None]
                atten=(1.+shrink).rsqrt() if mode==3 else l.rsqrt()
                self.basis=(proj,(1.-atten.float()))
        self.M=self.white(M.T).T.contiguous()
        self.trace=float(self.M.square().sum()/self.M.shape[1])
        self.M/=math.sqrt(self.trace)
        if make_gram:
            G=self.M.T.double()@self.M.double()
            self.G=G
        self.residual=float(R.norm()/target.norm())
    def white(self,y):
        v=y*self.scale
        if self.basis is None:return v
        U,b=self.basis
        return v-((v@U)*b)@U.T
    def rhs(self,y):return self.white(features(y)-self.bias)@self.M/math.sqrt(self.trace)
    def matrix(self,rho):
        G=self.G.clone()
        G.diagonal().add_(rho)
        L,info=torch.linalg.cholesky_ex(G)
        assert int(info)==0
        del G
        I=torch.eye(len(L),device="cuda",dtype=torch.float64)
        U=torch.cholesky_solve(I,L)
        B=(U*rho).float().contiguous()
        assert torch.isfinite(B).all()
        return B
def admm(B,b,rho,alpha,steps):
    # min .5 x'Gx - b'x + alpha * sum(x) subject to x in [0,1]^n.
    z=torch.zeros_like(b)
    u=torch.zeros_like(b)
    start=b@B/rho
    for j in range(1,max(steps)+1):
        v=start+(z-u)@B
        z=(v+u-alpha/rho).clamp(0.,1.)
        u=u+(v-z)
        if j in steps:yield j,z
def run(root,home,i):
    t=tick()
    kind=s.KINDS[i%4];mode=i//4
    model=Joint(home,kind,mode)
    x,y=g.load(home,"val")
    x=x.flatten(1)
    b=model.rhs(y)
    alpha=torch.tensor(SHRINK,device="cuda").repeat_interleave(len(x))[:,None]
    b0=b.repeat(len(SHRINK),1)
    print("build",i,kind,mode,model.trace,model.residual,round(tick()-t,2),flush=True)
    rows=[]
    for rho in REG:
        B=model.matrix(rho)
        t0=tick()
        for step,z in admm(B,b0,rho,alpha,ITER):
            now=tick()
            d=z.view(len(SHRINK),len(x),-1)-x
            err=d.norm(dim=2).div(x.norm(dim=1)).mean(1)
            assert err.isfinite().all()
            for j,sh in enumerate(SHRINK):
                rows.append(dict(kind=kind,mode=mode,rho=rho,shrink=sh,iterations=step,error=float(err[j]),
                    mae=float(d[j].abs().mean()),relative_forward=model.residual,scale=model.trace,
                    resolution=float(1.-B.diagonal().mean()),seconds=now-t,iteration_s=now-t0))
        print(i,rho,round(min(r["error"]for r in rows if r["rho"]==rho),6),round(tick()-t,2),flush=True)
        del B
    ar.put(root/f"r{i}.json",dict(rows=rows))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[];best=[]
    for i in range(8):
        rr=ar.get(root/f"r{i}.json")["rows"]
        rows+=rr
        q=min(rr,key=lambda q:q["error"])
        best.append(q)
        print(i,q["kind"],q["mode"],q["rho"],q["shrink"],q["iterations"],round(q["error"],6))
    table(root/"validation.csv",rows)
    table(root/"best.csv",best)
    pick=min(best,key=lambda q:q["error"])
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/s.ROOT/"sealed.json"),scores=ar.stamp(root/"validation.csv"),pick=pick))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","best.csv","sealed.json"],"pack438_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
