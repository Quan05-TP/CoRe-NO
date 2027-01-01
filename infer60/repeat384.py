"""Signed twin-filtered distribution alignment for unpaired coefficient learning.
One-sided sensors. No data pairs. No development sources used for the update.
"""
import sys,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from . import sound363 as w,learn364 as a,continue371 as u,test373 as v
from .mesh303 import tick
from .registry import ar,table,save
from .report69 import archive
ROOT="repeat384a"
LOCK="3a85b14a0309dfd77740258ae29b08f9fe56a05fe88abc9a86466ba6f7a96b72"
SEEDS=(29373,48093,59124,95044)
JOBS=[(j,m,kind)for j in range(4)for m in range(3)for kind in ("twin","profile")]
def tasks(i):
    # Pairs stay on the same card. Counterbalance which member is run first.
    cases=([i,i+4]if i<4 else[i+4])
    return [2*q+(k^(q%2))for q in cases for k in range(2)]
def filters(rng):
    f=torch.randn(12,1,7,7,generator=rng,device="cuda")
    f-=f.mean((2,3),keepdim=True)
    f[0]=0.;f[0,0,3,3]=1.
    f[1]=0.;f[1,0,3,2:5]=torch.tensor([-1.,2.,-1.],device=f.device)
    f[2]=f[1].transpose(-1,-2)
    f[3]=0.;f[3,0,3,2:5]=torch.tensor([-1.,0.,1.],device=f.device)
    f[4]=f[3].transpose(-1,-2)
    f[5]=0.;f[5,0,2:5,2:5]=1.
    return f/f.flatten(1).norm(dim=1)[:,None,None,None]
def score(x,y,g):
    # Hold the same signed, regularized backprojection fixed in both branches.
    # Exact gradient of tiled empirical 1D transport at refresh, no clipping.
    assert len(y)==2*len(x)
    d=x.detach().clone().requires_grad_(True)
    filt=filters(g)
    def project(z):
        n=len(z)
        a=F.conv2d(z.reshape(-1,1,64,64),filt,stride=2,padding=3)
        return a.view(n,len(filt),8,4,8,4).permute(1,2,4,0,3,5).reshape(-1,n*16)
    truth=torch.sort(project(y),dim=-1).values.reshape(len(filt)*64,-1,2).mean(2)
    scale=truth.square().mean(1,keepdim=True)
    power=scale.clamp_min(.15*scale.mean())
    a=torch.sort(project(d),dim=1).values
    value=((a-truth).square()/power).mean()
    grad=torch.autograd.grad(value,d)[0]
    assert grad.isfinite().all()
    return float(value),grad.detach()*len(x)
def fit(root,home,i):
    t=w.warm()
    seed,m,method=JOBS[i]
    assert ar.stamp(home/v.ROOT/"sealed.json")==LOCK
    c,row=v.speed(home,m)
    assert row["m"]==m and row["method"]=="precond"
    wave=w.Wave()
    ref=w.exemplars(home,m)
    y=w.training(home,m)
    geo=u.Geometry(y)
    rows=[]
    rng=torch.Generator(device="cuda").manual_seed(SEEDS[seed])
    for stage,(r,reg,lr,sz)in enumerate(((.0012,.0025,.003,40),(.00045,.0016,.0022,64),
                        (.00018,.001,.0016,96),(.00007,.00055,.0012,128))):
        # Preserve high-frequency components at every level.
        base=a.invmap(c)
        p=torch.zeros(1,1,sz,sz,device="cuda",requires_grad=True)
        opt=torch.optim.Adam([p],lr=lr)
        def field():return a.vmap(base+a.shortwave(p,128))
        for it in range(240):
            coef=field()
            alpha=w.coefficient(coef)
            if it%40==0:
                B=v.operator(wave,coef.detach())
                geo.refresh(B,r)
                del B
                signed=geo.solve(y,reg,True)
                discrepancy,grad=score(ref@geo.G,signed,rng)
                del signed
                transport=(grad@geo.U.T)/geo.std
                # The cross-source direction is refreshed with the common inverse.
                del grad
            iy=torch.randint(len(y),(16,),device="cuda",generator=rng)
            ix=torch.randint(len(ref),(16,),device="cuda",generator=rng)
            z=y[iy]
            src=geo.solve(z,reg,False)
            ff,tape=wave.forward(torch.cat([src,ref[ix]]),alpha.detach(),True)
            h,d=geo.gradient(ff[:len(src)]-z)
            d=d/(z.square().sum(1).mean().clamp_min(1.e-6))
            # Split independent adjoints so that magnitudes are matched in coefficient space.
            _,d0=wave.adjoint(d,alpha.detach(),tape[:,:16])
            _,d1=wave.adjoint(transport[ix]/len(ix),alpha.detach(),tape[:,16:])
            del tape
            f0=d0.norm().clamp_min(1.e-12)
            f1=d1.norm().clamp_min(1.e-12)
            weight={"twin":.60,"profile":0.,"patch":1.}[method]
            dc=((1.-float(method=="patch"))*d0+weight*(f0/f1)*d1)*50.
            opt.zero_grad(set_to_none=True)
            tv=sum(torch.diff(p,dim=q).square().mean()for q in (2,3))
            loss=(alpha*dc).sum()+.0002*tv
            loss.backward()
            opt.param_groups[0]["lr"]=lr*(.2+.4*(1.+math.cos(math.pi*it/240)))
            opt.step()
            if (it+1)%40==0:
                with torch.no_grad():
                    change=float((field()-c).norm()/c.norm())
                    fit=float((ff[:16]-z).norm()/z.norm())
                    assert math.isfinite(change+fit+discrepancy)
                rows.append(dict(slot=i,seed=seed,m=m,method=method,stage=stage,iteration=it+1,rate=r,
                       sw=discrepancy,fit=fit,change=change,norm0=float(f0),norm1=float(f1),
                       cosine=float((d0*d1).sum()/(f0*f1)),seconds=tick()-t))
        c=field().detach()
        print("stage",i,stage,round(fit,5),round(discrepancy,6),round(change,5),round(tick()-t,1),flush=True)
    f=root/f"speed{i}.npz"
    tag=save(f,c=c.cpu().numpy())
    ar.put(root/f"result{i}.json",dict(slot=i,m=m,method=method,stages=rows,sha=tag,path=f.name))
    print("done",i,seed,method,m,round(tick()-t,1),flush=True)
def summary(root,home):
    rows=[];items=[]
    for i,(seed,m,k)in enumerate(JOBS):
        d=ar.get(root/f"result{i}.json")
        assert (d["slot"],d["m"],d["method"])==(i,m,k)
        assert ar.stamp(root/d["path"])==d["sha"]
        rows+=d["stages"]
        items.append(dict(m=m,seed=seed,method=k,path=d["path"],sha=d["sha"]))
        print(i,m,k,*[round(rows[-1][q],6)for q in ("sw","fit","seconds")])
    table(root/"stages.csv",rows)
    ar.put(root/"sealed.json",dict(source=LOCK,seeds=SEEDS,items=items,run=ar.stamp(root/"stages.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["stages.csv","sealed.json"],"pack384_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:
        for i in tasks(int(job)):
            if not (root/f"result{i}.json").exists():fit(root,home,i)
        print("end",job,flush=True)
