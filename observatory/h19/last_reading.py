"""Minimax last measurement over a union of latent propagators.

At 74 readings there is one measurement left. The putative sensor's
value cannot be used to choose it. Evaluate the worst remaining range
on the JOINT (reading, hidden change) ellipses. Terms from two distinct
laws with incompatible measurement supports cannot be paired.
"""
import sys,json
from pathlib import Path
import numpy as np
from . import geometry,interval as I,uncertainty
from ..h15 import uniqueness
from ..h18.observability import thermal


def options(plan,channels):
    # The original 75th scalar plus a fixed array of near and distant sites.
    p=geometry.PLACES[plan]
    used=set(map(tuple,p[:-1]))
    order=[(*p[-1],0)]
    for t in (0,-2,-7,-12):
        for i,j in ((7,4),(11,4),(10,3),(4,11),(15,9),(10,15),(2,10),(9,0),
                    (12,18),(0,0),(18,2),(9,16),(5,3),(14,3),(3,5),(3,14)):
            for c in channels:
                if c==0 and (i,j,t)in used:continue
                if (i,j,t,c)not in order:order.append((i,j,t,c))
    a=np.array(order,dtype=int)
    if ((a[:,0]>=5)&(a[:,0]<15)&(a[:,1]>=5)&(a[:,1]<15)).any():
        raise ValueError("inside")
    if (a[:,2]>0).any():raise ValueError("time")
    return a


def ellipse(A,H,R,X):
    # Rows are independent 74-reading histories. Columns are candidate
    # locations, times and channels. Energy is one within each law.
    D,N,rank=I.coordinates(A)
    if rank!=len(A):raise ValueError("rank")
    b=X@D.T
    e=(1.-(b*b).sum(1,keepdims=True))
    if np.min(e)<-1.e-7:raise ValueError("outside ball")
    rho=np.maximum(e,0.)**.5
    mu=b@H[:,None]
    mid=b@R.T
    U=R@N
    q=N@H
    n=np.linalg.norm(U,axis=1)
    if n.min()<1.e-11:raise ValueError("redundant sensor")
    axis=(U@q)/n
    height=np.linalg.norm(q[None]-(U/n[:,None])*axis[:,None],axis=1)
    return mid,rho*n,mu,rho*axis,rho*height


def support(e,sign=1.):
    c,s,m,h,g=e
    length=np.hypot(h,g)
    position=c+sign*s*h/np.maximum(length,1.e-30)
    return position,m+sign*length


def pair(e,f,noise=0.,steps=40):
    # Max U_e(r1)-L_f(r2), |r1-r2|<=2*noise, for the same recorded
    # scalar. If unconstrained optima are incompatible, one inequality
    # binds. On the intersection the objective is concave in r1.
    if noise<0:raise ValueError("noise")
    c,s,m,a,b=e
    d,t,n,u,v=f
    top,h=support(e)
    bottom,l=support(f,-1.)
    free=abs(top-bottom)<=2.*noise
    shift=np.sign(top-bottom)*2.*noise
    d=d+shift
    lo=np.maximum(c-s,d-t)
    hi=np.minimum(c+s,d+t)
    ok=lo<=hi
    den=np.maximum(s,1.e-30)
    ted=np.maximum(t,1.e-30)
    def coords(w,cen,r):
        q=np.clip((w-cen)/r,-1.,1.)
        return q,np.maximum(0.,1.-q*q)**.5
    for _ in range(steps):
        q=(lo+hi)*.5
        x,xs=coords(q,c,den)
        y,ys=coords(q,d,ted)
        lx=(a-b*x/np.maximum(xs,1.e-24))/den
        ly=(u+v*y/np.maximum(ys,1.e-24))/ted
        move=lx>ly
        lo=np.where(move,q,lo)
        hi=np.where(move,hi,q)
    q=(lo+hi)*.5
    x,xs=coords(q,c,den)
    y,ys=coords(q,d,ted)
    val=m-n+a*x+b*xs-u*y+v*ys
    return np.where(free,h-l,np.where(ok,val,-np.inf))


def worst(bank,noise=0.,steps=40):
    origin=maxrange(bank)
    radius=np.maximum.reduce([pair(e,f,noise,steps)for e in bank for f in bank])*.5
    if (radius<0.).any()or not np.isfinite(radius).all():raise ValueError("range")
    if (radius>origin+2.e-8).any():raise ValueError("inconsistent")
    return radius


def maxrange(bank):
    z=[support(e)[1]for e in bank]
    w=[support(e,-1.)[1]for e in bank]
    return .5*(np.maximum.reduce(z)-np.minimum.reduce(w))


def instance(kind,layout,dt,obs,menu=None):
    # The final scalar may be newly positioned or use a different channel.
    menu=options(layout,(0,1,2)if kind=="acoustic"else (0,2))if menu is None else menu
    laws=I.matrices(kind,layout,dt)
    boxes=[]
    for param,(A,H)in zip(I.CASES[kind],laws):
        R=uniqueness.evaluate(menu,param,7) if kind=="acoustic"else thermal(menu,Ra=param,dt=dt)
        boxes.append(ellipse(A[:-1],H[0],R,obs))
    return menu,boxes


def evaluate(menu,boxes,noise=0.,train=None):
    baseline=maxrange(boxes)[:,0]
    if not np.allclose(maxrange(boxes),baseline[:,None]):raise ValueError("target changed")
    r=worst(boxes,noise)
    ix=np.arange(len(r))
    def summary(action):
        t=r[ix,np.broadcast_to(action,len(r))]
        rel=1.-t/baseline
        return dict(mean=float(t.mean()),reduction=float(100.*(1.-t.mean()/baseline.mean())),
            percent=float(100.*rel.mean()),
            median=float(100.*np.median(rel)),wins=float((t<r[:,0]-1.e-11).mean()))
    choice=r.argmin(1)
    p=menu[choice]
    # The best fixed test choice is allowed all 74-column test histories,
    # giving the fixed design an advantage. An additional fixed sensor
    # is selected from independent generated histories only.
    fixed=r.mean(0).argmin()
    s=menu[:,3]==0
    scalar=np.flatnonzero(s)[r[:,s].argmin(1)]
    seed=worst([boxes[1]],noise).argmin(1)
    assumed=summary(seed)
    top=np.bincount(choice,minlength=len(menu))
    hist=[dict(count=int(top[i]),choice=menu[i].tolist())for i in top.argsort()[::-1][:4]]
    oracle=summary(choice)
    if oracle["mean"]>summary(fixed)["mean"]+1.e-9:raise ValueError("selection")
    record=dict(noise=noise,prior=float(baseline.mean()),original=summary(0),
         scalar=summary(scalar),scheduled=summary(choice),given_second=assumed,
         best_fixed=summary(fixed),fixed_choice=menu[fixed].tolist(),
         pilot_count=len(r),menu=len(menu),distinct=int((top>0).sum()),popular=hist,
         velocity=float((p[:,3]!=0).mean()),recent=float((p[:,2]==0).mean()),
         better_fixed=float((r[ix,choice]<r[:,fixed]-1.e-11).mean()))
    # Re-select the strongest fixed sensor on each history bootstrap.
    rng=np.random.default_rng(35141)
    gains=r[ix,choice]
    z=[]
    for j in range(20):
        mult=rng.multinomial(len(r),np.ones(len(r))/len(r),size=500).astype(float)
        static=(mult@r).min(1)
        z.extend((100.*(1.-(mult@gains)/static)).tolist())
    record["relative_to_best_fixed"]=float(100.*(1.-gains.mean()/r[:,fixed].mean()))
    record["vs_fixed_interval"]=np.quantile(z,[.025,.975]).tolist()
    # Compare against the best fixed scalar on the identical sub-menu.
    alt=r[:,s].mean(0).min()
    record["fixed_scalar_mean"]=float(alt)
    record["scalar_vs_fixed"]=float(100.*(1.-r[ix,scalar].mean()/alt))
    if train is not None:
        pre=worst(train,noise).mean(0).argmin()
        record.update(reference=summary(pre),reference_choice=menu[pre].tolist())
    return record


def audit(target):
    report=[]
    for layout in geometry.PLANS:
        for kind,dt in uncertainty.PANELS:
            # Draw 74-column histories independently for a fixed reference.
            A=I.matrices(kind,layout,dt)
            before=[(a[:-1],h)for a,h in A]
            x,_=I.shared_observations(before,256,915073)
            ref,_=I.shared_observations(before,96,981093)
            menu,boxes=instance(kind,layout,dt,x[:,:74])
            _,v=instance(kind,layout,dt,ref,menu)
            unit=float(np.median(np.linalg.norm(ref,axis=1))/np.sqrt(74.))
            for sigma in (0.,.01):
                row=evaluate(menu,boxes,sigma*unit,v)
                row.update(layout=layout,kind=kind,scale=unit,noise_frac=sigma,
                    dt=dt if kind=="thermal"else 1.)
                report.append(row)
                print(layout,kind,dt,sigma,*(round(row[k]["reduction"],3)for k in (
                    "original","reference","best_fixed","given_second","scalar","scheduled")),flush=True)
    Path(target).write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":audit(sys.argv[1])
