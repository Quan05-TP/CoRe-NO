"""Blind branch fitting, predictions sealed before opening truth."""
import math,sys
from pathlib import Path
import torch,numpy as np
from . import sound363 as w,learn364 as a,continue371 as u,test373 as v,warm391 as prev,repeat384 as r0
from .registry import ar,table,save
from .mesh303 import tick
from .report69 import archive
ROOT="blind392a"
METHODS=("scalar","moment","early","late","twin","profile","timed")
def branch(c,wave,ref,y,method,budget=None):
    t=tick()
    fast=method=="timed"
    ticks=0
    geo=u.Geometry(y)
    rows=[]
    rng=torch.Generator(device="cuda").manual_seed(29373)
    for stage in range(20 if fast else 4):
        r,reg,lr,sz=((.0012,.0025,.003,40),(.00045,.0016,.0022,64),
                        (.00018,.001,.0016,96),(.00007,.00055,.0012,128))[min(stage,3)]
        if stage>=4:lr*=.6
        if fast and stage>=4 and tick()-t>=budget:break
        # Preserve high-frequency components at every level.
        base=a.invmap(c)
        p=torch.zeros(1,1,sz,sz,device="cuda",requires_grad=True)
        opt=torch.optim.Adam([p],lr=lr)
        def field():return a.vmap(base+a.shortwave(p,128))
        for it in range(240):
            if fast and stage>=4 and it%4==0 and tick()-t>=budget:break
            coef=field()
            alpha=w.coefficient(coef)
            if it%40==0:
                B=v.operator(wave,coef.detach())
                geo.refresh(B,r)
                del B
                if fast:
                    r0.filters(rng)
                    discrepancy=0.
                else:
                    signed=geo.solve(y,reg,True)
                    discrepancy,grad=r0.score(ref@geo.G,signed,rng)
                    del signed
                    transport=(grad@geo.U.T)/geo.std
                    del grad
            iy=torch.randint(len(y),(16,),device="cuda",generator=rng)
            ix=torch.randint(len(ref),(16,),device="cuda",generator=rng)
            z=y[iy]
            src=geo.solve(z,reg,False)
            ff,tape=wave.forward(src if fast else torch.cat([src,ref[ix]]),alpha.detach(),True)
            h,d=geo.gradient(ff[:len(src)]-z)
            d=d/(z.square().sum(1).mean().clamp_min(1.e-6))
            # Split independent adjoints so that magnitudes are matched in coefficient space.
            _,d0=wave.adjoint(d,alpha.detach(),tape[:,:16])
            if not fast:_,d1=wave.adjoint(transport[ix]/len(ix),alpha.detach(),tape[:,16:])
            else:d1=torch.zeros_like(d0)
            del tape
            f0=d0.norm().clamp_min(1.e-12)
            f1=d1.norm().clamp_min(1.e-12)
            weight=.60 if method=="twin"else 0.
            dc=(d0+weight*(f0/f1)*d1)*50.
            opt.zero_grad(set_to_none=True)
            tv=sum(torch.diff(p,dim=q).square().mean()for q in (2,3))
            loss=(alpha*dc).sum()+.0002*tv
            loss.backward()
            opt.param_groups[0]["lr"]=lr*(.2+.4*(1.+math.cos(math.pi*it/240)))
            opt.step()
            ticks+=1
            if (it+1)%40==0:
                with torch.no_grad():
                    change=float((field()-c).norm()/c.norm())
                    fit=float((ff[:16]-z).norm()/z.norm())
                    assert math.isfinite(change+fit+discrepancy)
                rows.append(dict(method=method,stage=stage,iteration=it+1,rate=r,
                       sw=discrepancy,fit=fit,change=change,norm0=float(f0),norm1=float(f1),
                       cosine=float((d0*d1).sum()/(f0*f1)),seconds=tick()-t))
        c=field().detach()
        print("stage",method,stage,round(fit,5),round(discrepancy,6),round(change,5),round(tick()-t,1),flush=True)

    return c,rows,dict(method=method,seconds=tick()-t,steps=ticks)
def decode(B,Y):
    l,Q=v.spec(B@B.T)
    model=v.View((B,Q,l),.01)
    u=model.measure(Y)
    return next(v.prox(model,u,True,.001,(64,)))[1]
def fit(root,home,i):
    t=w.warm()
    x,y=prev.read(home,i)
    wave=w.Wave()
    src=home/prev.ROOT
    # Wait for individual shard completion, then verify the whole warm-start ledger in summary.
    r=ar.get(src/f"r{i}.json")
    f=src/f"warm{i}.npz"
    assert ar.stamp(f)==r["sha"]and r["i"]==i
    with np.load(f,allow_pickle=False)as z:
        co={k:torch.from_numpy(z[k]).cuda()for k in METHODS[:4]}
    budget=None
    perf=[];stages=[]
    for method in (("twin","profile","timed")if i%2==0 else("profile","twin","timed")):
        p=root/f"state{i}_{method}.npz"
        log=root/f"state{i}_{method}.json"
        if not log.exists():
            c,stats,tot=branch(co["late"],wave,x,y,method,budget)
            stamp=save(p,c=c.cpu().numpy())
            ar.put(log,dict(method=method,warm=r["sha"],sha=stamp,log=stats,total=tot))
        rec=ar.get(log)
        assert ar.stamp(p)==rec["sha"] and rec["method"]==method and rec["warm"]==r["sha"]
        with np.load(p,allow_pickle=False)as z:co[method]=torch.from_numpy(z["c"]).cuda()
        if method=="twin":budget=rec["total"]["seconds"]
        perf.append(dict(m=i,**rec["total"]))
        stages.extend(dict(m=i,**s)for s in rec["log"])
        print("finished",i,perf[-1],flush=True)
    # Frozen speed estimates. Query measurements only, with no changes to any coefficient field.
    p=home/prev.SOURCE/"sealed.json"
    assert ar.stamp(p)==prev.LOCK
    f=p.parent/f"query{i}.npz"
    assert ar.stamp(f)==ar.get(p)["records"][i]["files"]["query"]
    with np.load(f,allow_pickle=False)as z:obs=torch.from_numpy(z["y"]).cuda()
    outputs={}
    for key in METHODS:
        B=v.operator(wave,co[key])
        pred=decode(B,obs)
        outputs[key]=pred.cpu().numpy()
        outputs[key+"_speed"]=co[key].cpu().numpy()
        print("predicted",i,key,round(tick()-t,1),flush=True)
    stamp=save(root/f"prediction{i}.npz",**outputs)
    ar.put(root/f"r{i}.json",dict(i=i,warm=r["sha"],pred=stamp,perf=perf,stages=stages,total=tick()-t))
    print("end",i,round(tick()-t,1),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(8)]
    f=home/prev.ROOT/"sealed.json"
    src=ar.get(f)
    assert src["sources"]==prev.LOCK
    for i,r in enumerate(rows):
        assert ar.stamp(root/f"prediction{i}.npz")==r["pred"] and src["records"][i]["sha"]==r["warm"]
    table(root/"stages.csv",[s for r in rows for s in r["stages"]])
    table(root/"times.csv",[s for r in rows for s in r["perf"]])
    ar.put(root/"sealed.json",dict(warm=ar.stamp(f),methods=METHODS,predictions=[r["pred"]for r in rows],
         times=ar.stamp(root/"times.csv"),stages=ar.stamp(root/"stages.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["times.csv","stages.csv","sealed.json"],"pack392_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
