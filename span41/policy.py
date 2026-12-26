"""Choose between a fitted front and a learned signed response.

No action or score can use co-batched test cases. The only paired
measurements and known responses used here are simulation controls
which never enter the reader fit. Report both expected improvement
and strict win frequency. A large win frequency alone is insufficient
to warrant an update on the spatial RMS objective.
"""
import torch
from frontier36 import decision as Q,risk
from pulse38 import admissible
from resolve31 import potential as P
from . import rays,pedestal,slowfit


def shared(x,cost):
    t=Q.stamp()
    phase=rays.predict(x,n=16384,degree=2,ridge=1.e-8,keep=6,steps=15,batch=96)
    cost["projection"]=Q.stamp()-t
    t=Q.stamp()
    cache=pedestal.cavity(x.device,degree=0,ridge=1.e-9,decay=.004)
    parts=[rays.fitted(block,cache,keep=6,steps=15) for block in x.split(96)]
    background=tuple(torch.cat(v)for v in zip(*parts))
    cost["alternative"]=Q.stamp()-t
    assert all(torch.isfinite(v).all()for v in background)
    t=Q.stamp()
    inferred=slowfit.predict(x,background[-1],phase[-1],ridge=1.e-9,spread=0.,
                             prior=0.,bounds=(-.04,.04))
    cost["profile"]=Q.stamp()-t
    assert all(torch.isfinite(v).all()for v in inferred)
    return phase,background,inferred


def switches(native,phase,background,inferred):
    peak,_,_,s=phase
    extra,_,_,q=background
    relaxed=s[:,-1:]>0.
    profile,t=inferred
    sharp=relaxed&(s[:,:1]>.999)
    accepted=(t[:,:1]>.999)&(t[:,1:2]<72.)&(s[:,:1]>.94)
    adjusted=(q[:,-1:]>0.)&(q[:,:1]>.999)&(s[:,:1]>.94)
    direct=torch.where(accepted,profile,native)
    with_pedestal=torch.where(adjusted,extra,native)
    loose=torch.where(relaxed,peak,native)
    fast=torch.where(sharp,peak,native)
    return direct,with_pedestal,loose,fast,accepted,adjusted


def descriptors(x,p,bench,stat,accepted):
    f,d=admissible.key(x,p,bench)
    # How concentrated and how leveraged is the fit? A sharp but
    # near-null extrapolation can have a very different risk.
    a,b,c,r,u,v,amp,h,tau=stat[:,:9].split(1,1)
    exterior=torch.cat([.49*(-(1.-a).clamp_min(1.e-5).log()),.44*(1.+7.*b).log(),
                        .67*c,.7*r.asinh(),.52*u.asinh(),.26*v.asinh(),.36*h,
                        1.65*accepted.double(),.56*tau],1)
    return torch.cat([f,exterior],1),d


def certify(features,p,y,neighbors=128,batch=384):
    phi,d=features
    m=len(y)
    assert len(p)>m>=neighbors
    v=p[:m].double()/d[:m]
    z=y.double()/d[:m]
    y2=z.square().mean(-1)
    dot=(z*v).mean(-1)
    p2=v.square().mean(-1)
    # Use actual, unsquared spatial RMS at a short fixed action grid.
    grid=p.new_tensor([0.,.16,.38,.62,.82,1.,1.12],dtype=torch.double)[None]
    err=(y2[:,None]+p2[:,None]*grid.square()-2.*dot[:,None]*grid).clamp_min(0.).sqrt()
    gain=err[:,:1]-err
    hit=(gain>0.).double()
    rows=[]
    for f in phi[m:].split(batch):
        w,idx,dist=P.nearest(f,phi[:m],neighbors,.86)
        effective=1./w.square().sum(-1,True)
        mean=lambda z:(w[:,None,:]@z).squeeze(1)
        g=gain[idx]
        prob=mean(hit[idx])
        average=mean(g)
        sd=(mean(g.square())-average.square()).clamp_min(0.).sqrt()
        # A fixed shift cost, not a target probability guarantee.
        margin=(.105+.028*dist.sqrt()+.40*effective.rsqrt()).clamp(max=.72)
        score=average-sd*margin
        j=score.argmax(-1,True)
        choose=lambda a:a.gather(1,j)
        nominal=prob[:,5:6]
        adopt=(score[:,5:6]>0.)&(nominal>.56)
        rows.append(torch.cat([nominal,choose(prob),nominal*adopt,
            grid[0,j],adopt.double(),average[:,5:6],sd[:,5:6],score[:,5:6],
            choose(average),choose(score),dist,effective],1))
    return torch.cat(rows)


def apply(key,x,v,y,phases,bench,preds,params,times):
    n=len(y)
    empty=key=="Free"
    t=Q.stamp()
    phase,back,profile=phases
    if empty:
        v=bench[0][0]
        for tag,arr in zip(("Front","SoftFront","ShrunkFront"),phase[:3]):
            preds[tag]=arr[n:]
        params.update(Burst=phase[-1][n:],Background=back[-1][n:],Profile=profile[-1][n:])
    p,b,u,c,fit,other=switches(v.double(),phase,back,profile)
    preds.update(Combined=p[n:],Pedestal=b[n:],Loose=u[n:],Sharp=c[n:])
    if empty:
        preds.update(ExactFront=p[n:]*fit[n:],BroadFront=b[n:]*other[n:])
    times["route"]=Q.stamp()-t
    t=Q.stamp()
    factor=certify(descriptors(x,p,bench,phase[-1],fit),p,y)
    preds.update(Caution=p[n:]*factor[:,3:4],Select=p[n:]*factor[:,4:5])
    params["Confidence"]=torch.cat([factor,fit[n:].double(),other[n:].double()],1)
    times["diagnosis"]=Q.stamp()-t
