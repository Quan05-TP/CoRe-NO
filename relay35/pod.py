"""Source-only Gappy POD, linear stochastic estimation and covariance tapers.

All choices use exactly the same cases. The joint snapshot concatenates
the observed levels with the hidden increments. Each observation vector
has its own nuisance offset and scale, removed before training and
reattached (scale only) after prediction. No target adaptation.
"""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from aperture32 import data as D, gaussian as G
from . import source,regimes
from inverse29.generators import grid


def lift(x,mode):
    v=x.astype(np.float64)
    v-=v.mean(1,keepdims=True)
    d=np.maximum(np.sqrt(np.mean(v**2,axis=1,keepdims=True)),1.e-10)
    if mode=="level":return v,d
    if mode=="rate":
        i,j=edges()
        a=v[:,i]-v[:,j]
        return a,np.maximum(np.sqrt(np.mean(a**2,axis=1,keepdims=True)),.005*d+1.e-10)
    raise ValueError(mode)


def edges():
    xyz=grid("Thermal1Now")[:75]
    pos={tuple(p):i for i,p in enumerate(xyz)}
    return np.array([(i,pos[x,y,t-1]) for i,(x,y,t) in enumerate(xyz)
                     if (x,y,t-1)in pos]).T


def operators(cov,mode):
    m=len(cov)-160
    i=np.eye(m)
    vals,u=np.linalg.eigh(cov)
    u=u[:,::-1]
    assert vals[0]>-1.e-7*vals[-1]
    for r in (3,6,12,24,40,55,66,74):
        if r>m:continue
        a,b=u[:m,:r],u[m:,:r]
        for lam in (1.e-6,.0004,.01,.08,.4):
            yield "GappyPOD",(r,lam),a@np.linalg.solve(a.T@a+lam*np.eye(r),b.T)
    xyz=grid("Thermal1Now").astype(float)
    x=xyz[:75]
    if mode=="rate":
        j,k=edges()
        x=(x[j]+x[k])*.5
    # One-shot ensemble analysis on joint observed and response
    # variables, without a known solver for the query.
    y=(xyz[75:235]+xyz[235:])*.5
    coords=np.vstack([x,y])
    d=coords[:,None]-coords[None,:]
    for length,lag in ((None,None),(3.,2.),(6.,3.),(12.,5.),(24.,10.),(5.,14.),(40.,1.5)):
        label="LSE" if length is None else "Localized"
        v=cov
        if length:
            dist=np.sum((d/[length,length,lag])**2,2)
            v=cov*np.exp(-.5*dist)
        for lam in (.000001,.0001,.001,.01,.05,.2,.7):
            yield label,(length,lag,lam),np.linalg.solve(v[:m,:m]+lam*i,v[:m,m:])


def apply(model,x):
    mode,mean,a=model
    z,s=lift(x,mode)
    return (z-s*mean[:-160])@a+s*mean[-160:]



def calibrate(covs,cal):
    names,j,x,y,g=cal
    y=y[:,D.I.CORE].astype(float)
    baseline=np.bincount(j,G.rms(y))
    assert np.min(baseline)>0.
    selected={}
    rows=[]
    for mode,(cov,mean) in covs.items():
        z,s=lift(x,mode)
        q=z-s*mean[:-160]
        b=s*mean[-160:][D.I.CORE]
        for k,setting,a in operators(cov,mode):
            score=np.mean(np.bincount(j,G.rms(y-q@a[:,D.I.CORE]-b))/baseline)
            assert np.isfinite(score)
            rows.append(dict(model=k,mode=mode,setting=str(setting),risk=score))
            if k not in selected or score<selected[k][0]:
                selected[k]=(score,(mode,mean,a),setting)
    return selected,rows


def stream(args):
    """Yield the expanded training bank before permutations, in small portions."""
    new,folder,root,older=args
    parts=[(folder,"Layer",0),(folder,"Gauss",0),(root,"Layer",0),(root,"Gauss",0),
           (folder,"periodic",0),(root,"Shot",1),(folder,"path",1),
           (new,"Room",1),(new,"Pulse",1),(root,"Width",2),(older,"flow",2),
           (folder,"eddy",2),(new,"Cross",2),(new,"Plume",2)]
    counts=np.zeros(3,dtype=int)
    for address,name,b in parts:
        with np.load(address/(name+"Study.npz"))as f:
            rows=f["values"]
        if rows.shape[-1]==493:
            rows=rows[...,np.r_[D.FIXED,333:493]]
            if name in ("Width","flow"):rows=rows.swapaxes(-3,-2)
            rows=rows.reshape(-1,4,235)
        if address==root and b==0:rows=rows[::2]
        if name=="Shot":
            s=np.std(rows[:,:,4:16],axis=2,ddof=1).mean(1).clip(.02)
            rows*=.03/s[:,None,None]
        cap=dict(periodic=20480,path=24576,eddy=24576).get(name)
        rows=rows[:cap]
        counts[b]+=len(rows)
        yield b,rows.reshape(-1,235)
        del rows
    np.testing.assert_equal(counts,[118784,135168,141312])


def accumulate(args):
    modes=("level","rate")
    counts=np.array([118784,135168,141312])*4
    cov=dict.fromkeys(modes,0.)
    mean=dict.fromkeys(modes,0.)
    for j,rows in stream(args):
        w=1./(3*counts[j])
        for start in range(0,len(rows),4096):
            b=rows[start:start+4096].astype(float)
            for mode in modes:
                v,s=lift(b[:,:75],mode)
                z=np.concatenate((v,b[:,75:]),1)/s
                cov[mode]+=w*(z.T@z)
                mean[mode]+=w*z.sum(0)
    return {k:(cov[k]-np.outer(mean[k],mean[k]),mean[k])for k in modes}


def train(args,dest):
    start=time.perf_counter()
    with threadpool_limits(1):
        d=accumulate(args)
        cal=source.select(source.lists(args,"Cal")+list(regimes.tests(args[0],"Cal")))
        best,sweep=calibrate(d,cal)
        for k,(risk,(mode,m,a),setup)in best.items():
            np.savez(dest/(k+".npz"),mode=mode,mean=m,a=a,setting=str(setup))
            print(k,risk,mode,setup,flush=True)
    return sweep,time.perf_counter()-start


def load(d,k):
    with np.load(d/(k+".npz"))as f:
        return str(f["mode"]),f["mean"],f["a"]


def development(args,dest,results):
    dest.mkdir(exist_ok=True,parents=True)
    results.mkdir(exist_ok=True,parents=True)
    sweep,t=train(args,dest)
    G.save(results/"sweep.csv",sweep)
    rows=[]
    clocks=[]
    for k in ("GappyPOD","LSE","Localized"):
        model=load(dest,k)
        with threadpool_limits(1):
            elapsed=0.
            for label,trial in (("Historical",source.released(args[2])),
                                ("Simulator",source.lists(args,"Check")+list(regimes.tests(args[0],"Check")))):
                for name,(x,y),g in trial:
                    if label=="Simulator":x=x[:768];y=y[:768]
                    mark=time.perf_counter()
                    p=apply(model,x)
                    elapsed+=time.perf_counter()-mark
                    assert p.shape==y.shape and np.isfinite(p).all()
                    rows.append(dict(model=k,panel=name,source=label,
                        **G.stats(y[:,D.I.CORE],p[:,D.I.CORE])))
        clocks.append(dict(model=k,joint=t,apply=elapsed))
        print(k,round(t,2),round(elapsed,2),*[round(v['skill'],2)for v in rows
                    if v['model']==k and v['source']=='Historical'],flush=True)
    G.save(results/"scores.csv",rows)
    G.save(results/"clocks.csv",clocks)
