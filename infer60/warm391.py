"""Prospective acoustic calibration. Uses observations and independent source exemplars only."""
import sys,math,time
from pathlib import Path
import torch,numpy as np
from . import sound363 as w,learn364 as a,moments366 as b,profile368 as early,continue371 as late,test373 as v
from .mesh303 import tick
from .registry import ar,table,save
from .report69 import archive
ROOT="warm391a"
SOURCE="fresh390a"
LOCK="53abeb5310285b2571c6e65617a202bd982d6b5c40bd91d1833b8790e580deea"
def read(home,m):
    f=home/SOURCE/"sealed.json"
    assert ar.stamp(f)==LOCK
    r=ar.get(f)["records"][m]
    assert r["i"]==m
    p=f.parent/f"observed{m}.npz"
    assert ar.stamp(p)==r["files"]["observed"]
    with np.load(p,allow_pickle=False)as data:
        assert sorted(data.files)==["x","y"]
        return tuple(torch.from_numpy(data[k]).cuda()for k in ("x","y"))
def scalar(wave,U):
    random=torch.Generator(device="cuda").manual_seed(918317)
    q=a.draw(64,random,4,"iid",None)
    cost=[]
    for j in range(1500,3951,150):
        c=torch.full((1,1,128,128),float(j),device="cuda")
        z=wave.forward(q,w.coefficient(c))[0]
        cost.append((float(a.energy(z,U)[0]),j))
    gap,value=min(cost)
    return torch.full_like(c,float(value)),gap
def moment(wave,x,y,U,c,m,t):
    rows=[]
    rng=torch.Generator(device="cuda").manual_seed(82841)
    probes=b.gen(160,rng,x)
    probe2=b.gen(192,rng,x)
    def sim(p,c):
        return torch.cat([wave.forward(z,w.coefficient(c))[0]for z in p.split(96)])
    for j,(sz,n,lr,k) in enumerate(b.STAGES):
        z=a.shortwave(a.invmap(c),sz).detach().requires_grad_(True)
        opt=torch.optim.Adam([z],lr=lr)
        metric=b.Metric(x,y,k)
        for it in range(n):
            coef=a.vmap(z)
            alpha=w.coefficient(coef)
            if it%9==0:anchor=sim(b.gen(192,rng,x),coef.detach())
            px=torch.cat([metric.avg,b.gen(12,rng,x),a.draw(8,rng,j,"iid",None)])
            p,tape=wave.forward(px,alpha.detach(),True)
            pr=p[:13].detach().requires_grad_(True)
            r=metric.loss(pr,anchor)
            d=torch.autograd.grad(r,pr)[0]
            entry,dr=a.energy(p[13:],U)
            wt=(.5,1.,2.,5.,8.)[j]
            grad=torch.cat([d,dr*wt])
            _,dc=wave.adjoint(grad,alpha.detach(),tape)
            del tape
            opt.zero_grad(set_to_none=True)
            tv=sum(torch.diff(z,dim=q).square().mean()for q in (2,3))
            ((alpha*dc).sum()+.0004*tv).backward()
            opt.param_groups[0]["lr"]=(lr)*(.1+.9*.5*(1+math.cos(math.pi*it/n)))
            opt.step()
        c=a.vmap(z).detach()
        x1=sim(probes,c)
        first,power,cov=metric.diagnose(x1)
        err=float(a.energy(sim(probe2,c),U)[0])
        assert math.isfinite(err)
        rows.append(dict(method="moments",m=m,stage=j,extent=sz,steps=n,pool=k,mean=first,power=power,
                    cov=cov,leak=err,speed=float(c.mean()),spread=float(c.std()),seconds=tick()-t))
        print(m,j,*[round(h,5)for h in (first,power,cov,err)],round(tick()-t,2),flush=True)

    return c,rows
def block(wave,x,y,U,c,m,t,second):
    g=torch.Generator(device="cuda").manual_seed(349861 if second else 4711)
    fixed=b.gen(96,g,x)
    geo=(late if second else early).Geometry(y)
    rows=[]
    def sim(x,c):
        return torch.cat([wave.forward(h,w.coefficient(c))[0]for h in x.split(96)])
    if second:
        args=((40,.003,.004,.004),(64,.0025,.0015,.003),(96,.0018,.0008,.002),
               (128,.0015,.00045,.0015),(128,.001,.0002,.001),(128,.0007,.0001,.0007))
        params=(2,1,1,1,1,1)
        n=320;period=64
    else:
        args=((24,.006,.04,.010),(48,.005,.018,.008),(64,.004,.008,.006),
              (96,.003,.004,.005),(128,.0025,.002,.004))
        params=(3,2,2,1,1)
        n=200;period=50
    for stage,(sz,lr,r,reg) in enumerate(args):
        metric=b.Metric(x,y,params[stage])
        p=a.shortwave(a.invmap(c),sz).detach().requires_grad_(True)
        opt=torch.optim.Adam([p],lr=lr)
        for it in range(n):
            coef=a.vmap(p)
            alpha=w.coefficient(coef)
            if it%period==0:geo.refresh(v.operator(wave,coef.detach()),r)
            if it%10==0:anchor=sim(b.gen(192,g,x),coef.detach())
            idx=torch.randint(len(y),(16,),generator=g,device="cuda")
            z=y[idx]
            pseudo=geo.solve(z,reg,False)
            probes=a.draw(8,g,min(stage,4),"iid",None)
            px=torch.cat([pseudo,metric.avg,b.gen(8,g,x),probes])
            field,history=wave.forward(px,alpha.detach(),True)
            h,d=geo.gradient(field[:16]-z)
            d=d/(z.square().sum(1).mean().clamp_min(1.e-6))
            m1=field[16:25].detach().requires_grad_(True)
            cost=metric.loss(m1,anchor)
            d1=torch.autograd.grad(cost,m1)[0]
            leak,d2=a.energy(field[25:],U)
            gp=50. if second else (30.,50.,80.,100.,120.)[stage]
            grad=torch.cat([gp*d,d1*(.4 if second else 1.),(2. if second else 5.)*d2])
            _,dc=wave.adjoint(grad,alpha.detach(),history)
            del history
            tv=sum(torch.diff(p,dim=q).square().mean()for q in (2,3))
            opt.zero_grad(set_to_none=True)
            ((alpha*dc).sum()+tv*.0002).backward()
            opt.param_groups[0]["lr"]=lr*(.2+.4*(1.+math.cos(math.pi*it/n)))
            opt.step()
        c=a.vmap(p).detach()
        out=sim(fixed,c)
        avg=float(a.energy(out,U)[0])
        assert math.isfinite(avg)
        rows.append(dict(m=m,phase=int(second),stage=stage,n=n,leakage=avg,fit=float((field[:16]-z).norm()/z.norm()),seconds=tick()-t))
        print("step",m,int(second),stage,round(rows[-1]["fit"],5),round(tick()-t,1),flush=True)
    return c,rows
def run(root,home,i):
    t=w.warm()
    x,y=read(home,i)
    wave=w.Wave()
    U,_,orth=w.subspace(y)
    c0,gap=scalar(wave,U)
    print("ready",i,len(U),float(c0.mean()),gap,flush=True)
    c1,r1=moment(wave,x,y,U,c0,i,t)
    c2,r2=block(wave,x,y,U,c1,i,t,False)
    c3,r3=block(wave,x,y,U,c2,i,t,True)
    p=root/f"warm{i}.npz"
    tag=save(p,**{k:v.cpu().numpy()for k,v in zip(("scalar","moment","early","late"),(c0,c1,c2,c3))})
    ar.put(root/f"r{i}.json",dict(i=i,rank=len(U),start=float(c0.mean()),fit=gap,
           seconds=tick()-t,moments=r1,profiles=r2+r3,sha=tag))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(8)]
    for i,r in enumerate(rows):assert ar.stamp(root/f"warm{i}.npz")==r["sha"]
    ar.put(root/"sealed.json",dict(sources=LOCK,records=rows))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json"],"pack391_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
