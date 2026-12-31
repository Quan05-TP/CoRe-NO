"""Falsify finite-family certificates on previously opened studies only."""
from pathlib import Path
import time,sys,csv,torch,numpy as np
from . import dev105 as dev,guard109 as guard,operator105 as op,resolve_dev88 as data
from . import rule84 as r,history88 as net,bridge89 as bridge
from .design80 import ctr
from .report69 import archive
from .registry import table,ar
norm=guard.norm
ratio=guard.ratio


def assess(n,g,candidates,values,refs,truth,gate,unit,h106):
    # Calculate predictions and support with the answers removed. Truth
    # enters only the separate distance-to-hull and scoring operations.
    nreq=len(candidates)
    p=guard.evidence(values)
    sets=guard.sets(p)
    assert candidates.shape==(nreq,6,16)and refs.shape==(nreq,8,16)
    pos,dist=guard.project(candidates,refs,sets)
    axis,low,high=guard.certify(candidates,refs,sets,pos)
    levels=[np.broadcast_to(unit[:,None,None]*a,low.shape)for a in guard.RADII]
    mv=[guard.safe(axis,low,z) for z in levels]
    # Truth appears for the first time here.
    _,tdist=guard.project(candidates,truth[:,None],sets)
    target=norm(truth)
    T=target.sum()
    raw=truth[:,None,None,:]-refs[:,None]
    true=norm(raw)
    fallback=true.sum(0)/T
    support=np.mean(raw*axis,axis=-1)
    top=np.max(norm(candidates),1)
    eps=1.e-9*(top+target+unit)[:,None,None]
    records=[]
    for j,rad in enumerate(guard.RADII):
        step=mv[j]
        offered=norm(step)
        level=levels[j]
        guaranteed=offered>eps
        ok=tdist<=level+eps
        clean=(support>=low-level-eps)
        for k,w in (("All",1.),("Gate",gate[:,None,None])):
            proposed=step*np.asarray(w)[...,None]
            err=norm(raw-proposed)
            achieved=true**2-err**2
            expected=(2.-w)*w*offered**2
            tol=2.e-10*(true**2+offered**2+unit[:,None,None]**2)
            bad=achieved<expected-tol
            # Only demand a bound when the true residual meets the assumption.
            if (bad & ok).any():
                extra=2.*norm(proposed)*eps
                assert not ((achieved+extra<expected-tol) & ok).any()
            bound=(high-low)
            def avg(x):
                return np.mean(np.broadcast_to(x,offered.shape),2)
            def fraction(x):
                return (avg(x)*target[:,None]).sum(0)/T
            risk=avg(err).sum(0)/T
            for h,mass in enumerate(guard.MASS):
                records.append(dict(panel=n,gap=g,coverage=mass,radius=rad,policy=k,
                     requests=nreq,base=float(fallback.mean()),
                     primary=float(norm(h106-truth[:,None]).sum()/T/8.),
                     risk=float(risk[h]),loss=float(risk[h]-fallback.mean()),
                     included=float(fraction(ok)[h]),support=float(fraction(clean)[h]),
                     active=float(fraction(guaranteed)[h]),
                     overclaim=float(fraction(bad)[h]),
                     worse=float(fraction(err>true+eps)[h]),
                     better=float(fraction(err<true-eps)[h]),
                     hull_distance=float(tdist[:,h,0].sum()/T),
                     displacement=float(avg(norm(proposed))[:,h].sum()/T),
                     norm_gap=float(avg(bound)[:,h].sum()/T),
                     mean_count=float(sets[:,h].sum(1).mean())))
    return records


@torch.no_grad()
def run(root,home,i,count):
    torch.set_num_threads(1)
    allrows=[]
    start=time.monotonic()
    for j,(n,g,args,dc,y) in enumerate(data.setup(home)):
        if j%count!=i:continue
        x,g,k,f,u,t=args
        unit=x[1][:,20:]
        z,v,L=dev.load(home,n,g)
        free=op.conditional(z,v,L,unit,g)
        c=ctr(z[:,:,:,0])
        kn=data.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        historic=r.solve(*x)[0]
        refs=[]
        preds=[]
        for slot in range(8):
            chart=net.read(home/"history88a",n,g,slot,"time")
            out,ds=bridge.evaluate(*args,chart)
            basic=op.spatial(x,g,k,out,ds,historic,*kn,chart)[0]
            preds.append(op.component(free,basic))
            refs.append(basic)
        def arr(x):return x.flatten(0,1).numpy()
        rows=assess(n,g,arr(c),arr(v),arr(torch.stack(refs,2)),arr(ctr(y.double())),
                      arr(free["w"]),arr(unit),arr(torch.stack(preds,2)))
        allrows.extend(rows)
        print("ready",n,g,len(rows),round(time.monotonic()-start,2),flush=True)
    ar.put(root/f"score{i}.json",dict(count=count,rows=allrows))
    print("end",i,flush=True)


def finish(root,home,count):
    rows=[]
    for i in range(count):
        u=ar.get(root/f"score{i}.json")
        assert u["count"]==count
        rows+=u["rows"]
    assert len(rows)==576 and len(set(tuple(q[k]for k in
           ("panel","gap","coverage","radius","policy"))for q in rows))==len(rows)
    table(root/"guard.csv",rows)
    for u in sorted(rows,key=lambda z:z["panel"]):
        if (u["gap"],u["coverage"],u["radius"],u["policy"])==(14,1.,.25,"All"):
            print(u["panel"],*(round(u[k],5)for k in
                ("base","primary","risk","included","support","active","overclaim","worse",
                 "better","hull_distance","norm_gap")),flush=True)
    print("largest normalized gap",max(q["norm_gap"]for q in rows),flush=True)
    archive(home,root,["guard.csv"],"pack109_")


if __name__=="__main__":
    q,h,i,k=sys.argv[1:]
    if i=="finish":finish(Path(q),Path(h),int(k))
    else:run(Path(q),Path(h),int(i),int(k))
