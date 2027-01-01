"""Unpaired migration derivative. Tests do not use any true media, sources or scores."""
from pathlib import Path
import math,sys,torch,numpy as np
from torch.nn import functional as F
from .registry import ar,table
from .report69 import archive
from .mesh303 import tick
from . import repeat384 as r,warm391 as w,sound363 as s,test373 as v,continue371 as c
ROOT="deriv403a"
LOCK="62b1ede66a33a122acd96fb7e7a8ce316b37ae0d4928ea6436e881abe8184815"
def score(x,y,filt):
    # Equal empirical mass in the sorted projections. CDF denominators frozen at refresh.
    assert len(y)==2*len(x)
    def project(z):
        n=len(z)
        u=F.conv2d(z.reshape(-1,1,64,64),filt,stride=2,padding=3)
        return u.view(n,len(filt),8,4,8,4).permute(1,2,4,0,3,5).reshape(-1,n*16)
    x0=x.detach().requires_grad_(True)
    y0=y.detach().requires_grad_(True)
    u=project(x0).sort(1).values
    t=project(y0).sort(1).values.view(len(filt)*64,-1,2)
    power=t.detach().mean(2).square().mean(1,keepdim=True)
    energy=power.clamp_min(.15*power.mean())
    # Keep the within-pair spread in the W2 objective when also differentiating y.
    loss=((u[:,:,None]-t).square()/energy[...,None]).mean()
    gx,gy=torch.autograd.grad(loss,(x0,y0))
    return float(loss),gx,gy
def gradient(C,R,rate,x,y,z,gx,gy):
    # R is the inverse of C C^T + rate I. The rate and whitening are held fixed.
    # x -> x C C^T R, y -> z = y C^T R. R determined by the same C on both sides.
    A=(x.T@gx)
    W=R@C
    sim=rate*(R@(A+A.T))@W
    q=gy@R
    inv=q.T@y-(q.T@z+z.T@q)@C
    return sim,inv
def check(i):
    dev="cuda"
    torch.manual_seed(3301+i)
    dtype=torch.float64
    draw=lambda *shape:torch.randn(*shape,device=dev,dtype=dtype)
    n=48*(1+i)
    A=draw(n,3*n)/math.sqrt(3*n)
    rate=.008
    x=draw(97,n);y=draw(194,3*n)
    gx=draw(*x.shape);gy=draw(194,n)
    E=torch.eye(n,device=dev,dtype=dtype)
    def loss(M):
        R=torch.linalg.inv(M@M.T+rate*E)
        z=y@M.T@R
        u=x@M@M.T@R
        return (u*gx).sum()+(z*gy).sum(),z,R
    A.requires_grad_(True)
    val,z,R=loss(A)
    ref=torch.autograd.grad(val,A)[0]
    A=A.detach()
    g1,g2=gradient(A,R.detach(),rate,x,y,z.detach(),gx,gy)
    G=g1+g2
    e=float((G-ref).norm()/ref.norm())
    errs=[]
    for j in range(12):
        B=draw(*A.shape)
        B/=B.norm()
        h=1.e-4
        fd=(loss(A+h*B)[0]-loss(A-h*B)[0])/(2*h)
        errs.append(float((fd-(G*B).sum()).abs()/(1.+fd.abs())))
    assert e<1.e-9 and max(errs)<1.e-6
    return dict(autodiff=e,fd=max(errs))
def read(home,i):
    info=home/w.ROOT/"sealed.json"
    assert ar.stamp(info)==LOCK
    src=info.parent/f"warm{i}.npz"
    assert ar.stamp(src)==ar.get(info)["records"][i]["sha"]
    with np.load(src,allow_pickle=False)as d:coef=torch.from_numpy(d["late"]).cuda()
    return coef
def run(root,home,i):
    t=s.warm();proof=check(i)
    rng=torch.Generator(device="cuda").manual_seed(29373)
    wave=s.Wave()
    rows=[]
    for j in (i,i+4):
        x,y=w.read(home,j)
        coef=read(home,j)
        B=v.operator(wave,coef)
        geo=c.Geometry(y)
        geo.refresh(B,.0012)
        f=r.filters(rng)
        z=geo.solve(y,.0025,True)
        loss,gx,gy=score(x@geo.G,z,f)
        sim,inv=gradient(geo.C,geo.D,geo.s,x,y/geo.std,z,gx,gy)
        fixed=x.T@gx@geo.U.T
        full=sim+inv
        def angle(g,h):return float((g*h).sum()/g.norm()/h.norm())
        U=torch.randn(16384,128,device="cuda",generator=rng)
        g=full/geo.std
        p=torch.linalg.qr(g@U,mode="reduced")[0]
        q=torch.linalg.qr(g@(g.T@p),mode="reduced")[0]
        power=(q.T@g)
        e=torch.linalg.eigvalsh(power@power.T).flip(0).cumsum(0)/g.square().sum()
        record=dict(m=j,sw=loss,ratio=float(full.norm()/fixed.norm()),inv=float(inv.norm()/full.norm()),
                    cosine=angle(full,fixed),cosine_white=angle(g,fixed/geo.std),
                    rank16=float(e[15]),rank64=float(e[63]),rank128=float(e[-1]),seconds=tick()-t,**proof)
        print(record,flush=True)
        rows.append(record)
    ar.put(root/f"r{i}.json",dict(rows=rows))
    print("end",i,flush=True)
def summary(root,home):
    rows=[r for i in range(4)for r in ar.get(root/f"r{i}.json")["rows"]]
    table(root/"proof.csv",rows)
    for k in rows[0]:
        x=[r[k]for r in rows]
        print(k,np.min(x),np.mean(x),np.max(x))
    ar.put(root/"sealed.json",dict(source=LOCK,sha=ar.stamp(root/"proof.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["proof.csv","sealed.json"],"pack403_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
