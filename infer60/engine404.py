"""Matched operator updates through a changing inverse and variance-controlled probes.
Exploratory on H390. Input files remain disjoint from scoring.
"""
from pathlib import Path
import math,sys,numpy as np,torch
from . import sound363 as w,learn364 as a,continue371 as u,test373 as v,warm391 as prev,repeat384 as r0
from . import deriv403 as l,blind392 as b
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="engine404a"
METHODS=("fixed","implicit","bridge")
SEED=29373
def sketch(A,rng,k=10):
    # Orthogonal range with one power iteration. Top-k deterministic directions plus an unbiased tail.
    d=torch.randn(A.shape[1],64,generator=rng,device=A.device)
    Q=torch.linalg.qr(A@d,mode="reduced")[0]
    Q=torch.linalg.qr(A@(A.T@Q),mode="reduced")[0]
    U=Q.T@A
    lam,V=torch.linalg.eigh(U@U.T)
    P=Q@V[:,-k:]
    ratio=float(lam[-k:].sum()/A.square().sum())
    return P,ratio
def probe(A,P,rng):
    n=16-P.shape[1]
    W=torch.randn(A.shape[0],n,generator=rng,device=A.device)
    W=(W-P@(P.T@W))/math.sqrt(n)
    L=torch.cat([P,W],1).T.contiguous()
    return L,L@A
def transformed(geo,ref,y,filt,key):
    # C is standardized. R=(C C^T+sI)^-1 and P=I-sR.
    z=geo.solve(y,0.,True)
    loss,dx,dy=l.score(ref@geo.G,z,filt)
    sim,inv=l.gradient(geo.C,geo.D,geo.s,ref,y/geo.std,z,dx,dy)
    fixed=ref.T@dx@geo.U.T
    if key=="fixed":A=fixed
    elif key=="implicit":A=sim+inv
    else:A=.5*fixed+.5*(sim+inv)
    return loss,A/geo.std
def branch(c,wave,ref,y,method):
    t=tick()
    geo=u.Geometry(y)
    rows=[]
    rng=torch.Generator(device="cuda").manual_seed(SEED)
    random=torch.Generator(device="cuda").manual_seed(124661)
    for stage in range(4):
        r,reg,lr,sz=((.0012,.0025,.003,40),(.00045,.0016,.0022,64),
                        (.00018,.001,.0016,96),(.00007,.00055,.0012,128))[stage]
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
                discrepancy,A=transformed(geo,ref,y,r0.filters(rng),method)
                P,capture=sketch(A,random)
            iy=torch.randint(len(y),(16,),device="cuda",generator=rng)
            torch.randint(len(ref),(16,),device="cuda",generator=rng)
            z=y[iy]
            src=geo.solve(z,reg,False)
            basis,grad=probe(A,P,random)
            ff,tape=wave.forward(torch.cat([src,basis]),alpha.detach(),True)
            h,d=geo.gradient(ff[:16]-z)
            d=d/(z.square().sum(1).mean().clamp_min(1.e-6))
            _,d0=wave.adjoint(d,alpha.detach(),tape[:,:16])
            _,d1=wave.adjoint(grad,alpha.detach(),tape[:,16:])
            del tape
            f0=d0.norm().clamp_min(1.e-12)
            f1=d1.norm().clamp_min(1.e-12)
            dc=(d0+.60*(f0/f1)*d1)*50.
            opt.zero_grad(set_to_none=True)
            tv=sum(torch.diff(p,dim=q).square().mean()for q in (2,3))
            ((alpha*dc).sum()+tv*.0002).backward()
            opt.param_groups[0]["lr"]=lr*(.2+.4*(1.+math.cos(math.pi*it/240)))
            opt.step()
            if (it+1)%40==0:
                change=float((field()-c).norm()/c.norm())
                fit=float((ff[:16]-z).norm()/z.norm())
                assert math.isfinite(change+fit+discrepancy+capture)
                rows.append(dict(method=method,stage=stage,iteration=it+1,rate=r,sw=discrepancy,fit=fit,
                    change=change,norm0=float(f0),norm1=float(f1),capture=capture,
                    cosine=float((d0*d1).sum()/(f0*f1)),seconds=tick()-t))
        c=field().detach()
        print("stage",method,stage,round(fit,5),round(discrepancy,6),round(capture,4),round(tick()-t,1),flush=True)
    return c,rows,dict(method=method,seconds=tick()-t,steps=960)
def fit(root,home,i):
    t=w.warm()
    x,y=prev.read(home,i)
    wave=w.Wave()
    init=l.read(home,i)
    order=[METHODS[(q+i)%3]for q in range(3)]
    times=[];stages=[]
    co={}
    for method in order:
        f=root/f"state{i}_{method}.npz"
        log=f.with_suffix(".json")
        if not log.exists():
            c,rows,perf=branch(init,wave,x,y,method)
            tag=save(f,c=c.cpu().numpy())
            ar.put(log,dict(method=method,warm=l.LOCK,sha=tag,rows=rows,perf=perf))
        obj=ar.get(log)
        assert obj["warm"]==l.LOCK and obj["method"]==method and ar.stamp(f)==obj["sha"]
        with np.load(f,allow_pickle=False)as g:co[method]=torch.from_numpy(g["c"]).cuda()
        times.append(dict(m=i,**obj["perf"]))
        stages.extend(dict(m=i,**r)for r in obj["rows"])
        print("done",i,method,round(tick()-t,1),flush=True)
    p=home/prev.SOURCE/"sealed.json"
    assert ar.stamp(p)==prev.LOCK
    f0=p.parent/f"query{i}.npz"
    assert ar.stamp(f0)==ar.get(p)["records"][i]["files"]["query"]
    with np.load(f0,allow_pickle=False)as g:obs=torch.from_numpy(g["y"]).cuda()
    out={}
    for key in METHODS:
        out[key]=b.decode(v.operator(wave,co[key]),obs).cpu().numpy()
        out[key+"_speed"]=co[key].cpu().numpy()
    tag=save(root/f"prediction{i}.npz",**out)
    ar.put(root/f"r{i}.json",dict(times=times,stages=stages,sha=tag))
    print("end",i,round(tick()-t,1),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(8)]
    for i,r in enumerate(rows):assert ar.stamp(root/f"prediction{i}.npz")==r["sha"]
    table(root/"stages.csv",[s for r in rows for s in r["stages"]])
    table(root/"times.csv",[s for r in rows for s in r["times"]])
    ar.put(root/"sealed.json",dict(warm=l.LOCK,methods=METHODS,predictions=[r["sha"]for r in rows],
         times=ar.stamp(root/"times.csv"),stages=ar.stamp(root/"stages.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["times.csv","stages.csv","sealed.json"],"pack404_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
