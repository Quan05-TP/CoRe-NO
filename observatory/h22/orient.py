"""Transfer tests using one observed trace at a time. Development only.

Disentangle a weak rate from a reversal without using absolute gauge
or a system label. Compare observed time orientation, polarity, rate
and the conditional response to a local change in the measured speed.
Uses complete older archives for development and simulation fit only.
"""
import sys,json
from pathlib import Path
import numpy as np
from . import bank as B

def coordinates(plan):
    # Exact nonuniform-time least-squares slope about the latest reading at
    # each station and the component of each trace orthogonal to that slope.
    xy,t=plan[:,:2],plan[:,2].astype(float)
    _,inverse=np.unique(xy,axis=0,return_inverse=True)
    h=np.eye(len(np.unique(inverse)))[inverse]
    h=h/np.linalg.norm(h,axis=0)
    level=h@h.T
    trend=h*t[:,None]
    trend-=level@trend
    trend=trend/np.linalg.norm(trend,axis=0)
    slope=trend@trend.T
    whole=np.eye(len(t))
    # Per-station exact sign reversal of changes about the temporal mean
    # is not time reversal for curved signals.
    return np.stack([level-1./len(t),slope,whole-level-slope])

def measured(x,plan):
    p=coordinates(plan)
    x=x.astype(float)
    z=x-x.mean(1,keepdims=True)
    s=B.rms(z).clip(1.e-8)
    u=z/s[:,None]
    pieces=np.stack([u@v for v in p],1)
    width=B.rms(pieces)
    diff=B.rms(u[:,:8]-u[:,8:16])
    speed=B.rms(pieces[:,1:].sum(1))
    # A common angular model is appropriate for the three standardized
    # subspaces. Magnitude information is retained separately.
    unit=pieces/(width[:,:,None]+.004)
    return u,s,pieces,width,diff,speed,unit

def operators(a,plan):
    u,s,p,w,d,e,z=measured(a[:,:75],plan)
    y=a[:,75:].astype(float)/s[:,None]
    rms=B.rms(y)
    scale=np.sqrt((d+.001)*(e+.001))
    h=np.column_stack([np.log(d+.001),np.log(e+.001),
                       np.log((w[:,2]+.001)/(w[:,1]+.001))])
    med=np.median(h,axis=0)
    dev=(h-med).clip(-2.5,2.5)
    cov=dev.T@dev/len(h)+.095*np.eye(3)
    # Make a reflection-odd direction, a reflection-even offset, and the
    # response to curvature distinct identifiable regression functions.
    # Evaluation of them will not require an auxiliary target.
    v=z.reshape(len(u),-1)
    q=np.column_stack([np.ones(len(u)),v,dev])
    v0=np.column_stack([u,np.ones(len(u))])
    mat=u.T@u/len(u)+.03*np.eye(75)
    def regression(h,target,r):
        k=h.T@h/len(h)+r*np.eye(h.shape[1])
        return np.linalg.solve(k,h.T@target/len(h))
    target=(y/(scale[:,None]+.003)).clip(-4,4)
    beta=regression(q,target,.20)
    plain=regression(v0,target,.04)
    # Use the signature of temporal drift relative to a station level.
    # Delayed spatial cross-products distinguish a converging profile
    # from an equally fast departing one.
    rot=z[:,0]+.65*z[:,2]
    flow=z[:,1]
    xcov=rot.T@flow/len(u)
    jac=xcov-xcov.T
    return (np.linalg.inv(mat),np.linalg.slogdet(mat)[1],med,np.linalg.inv(cov),
            np.linalg.slogdet(cov)[1],beta,plain,jac,xcov)

def score(banks,x,plan):
    u,s,p,w,d,e,z=measured(x,plan)
    scale=np.sqrt((d+.001)*(e+.001))+.003
    h=np.column_stack([np.log(d+.001),np.log(e+.001),
                       np.log((w[:,2]+.001)/(w[:,1]+.001))])
    v=z.reshape(len(u),-1)
    pieces=[]
    for prec,det,med,hp,hd,beta,plain,jac,xc in banks:
        ll=-.5*(det+74*np.log(((u@prec)*u).sum(1).clip(1.e-8)/74.))
        dev=h-med
        speed=-.5*(hd+(dev@hp*dev).sum(1))
        k=(z[:,0]+.65*z[:,2])
        current=((k@jac)*z[:,1]).sum(1)/max(np.linalg.norm(jac),.001)
        cross=((k@xc)*z[:,1]).sum(1)/max(np.linalg.norm(xc),.001)
        b=beta[1:226].reshape(3,75,16)
        odd=np.stack([z[:,j]@b[j]for j in range(3)],1)
        ev=beta[0]+dev.clip(-2.5,2.5)@beta[-3:]
        alt=u@plain[:-1]+plain[-1]
        pieces.append((ll,speed,current,cross,odd,ev,alt))
    ll,speed,current,cross,odd,ev,alt=map(lambda x:np.stack(x,1),zip(*pieces))
    def weights(a):
        j=np.exp(a-a.max(1,keepdims=True))
        return j/j.sum(1,keepdims=True)
    rho=.21*ll+.78*speed
    path=.9*np.tanh(current/7.)+.45*np.tanh(cross/12.)
    base=weights(rho+path)
    out={}
    def combine(a,v):return np.einsum("bi,bij->bj",a,v)
    def save(k,v):
        out[k]=v*(s*scale)[:,None]
    signed=odd.sum(2)
    full=signed+ev
    for k,v in [("full",full),("no_level",full-odd[:,:,0]),
                ("no_trend",full-odd[:,:,1]),("no_bend",full-odd[:,:,2]),
                ("reverse_trend",full-2*odd[:,:,1]),("reverse_all",ev-signed),
                ("even",ev),("odd",signed),("raw",alt)]:
        save(k,combine(base,v))
    for k,v in [("no_rate",.21*ll+path),("no_current",rho),
                ("rate",.78*speed),("opposite",rho-path),("no_shape",.78*speed+path)]:
        save(k,combine(weights(v),full))
    return out

def sources(sim,cross,mode,extra=True):
    batches=B.rows(sim,"fit")
    names=list(B.SOURCE)
    if extra:
        from . import blocks
        names+=["xlayer","xsmooth","xheat","xslab"]
        for name,m in zip(("strata","bumps","bumpforce","slab"),(12,12,384,320)):
            files=blocks.access(cross,name,"fit")[:m]
            if len(files)!=m:raise ValueError(name)
            batches.append(np.concatenate([np.load(f)["x"]for f in files]))
    return names,[B.select(x,mode)for x in batches]

def main(sim,cross,out):
    from . import contrast as C
    doc={}
    for mode in B.MODES:
        plan=B.geometry(mode)[0]
        names,inputs=sources(sim,cross,mode)
        ops=[operators(a,plan)for a in inputs]
        calib=B.rows(sim,"cal")
        m=min(map(len,calib))
        a=np.vstack([B.select(r[:m],mode)for r in calib])
        base=score(ops,a[:,:75],plan)
        keys=list(base)
        q=np.stack(list(base.values()),1)
        s=B.rms(a[:,75:])+.25*a[:,:75].std(1)+1.e-8
        # Only the intact mapping sets the overall units, and every
        # fixed-weight falsification shares them.
        gamma=float(C.optimize(q[:,:1]/s[:,None,None],a[:,75:]/s[:,None])[0])
        records={}
        for k,a in B.dev(sim).items():
            v=B.select(a,mode)
            y=v[:,75:].astype(float)
            z=score(ops,v[:,:75],plan)
            vals={name:B.status(y,field*gamma)for name,field in z.items()}
            rec=dict(scores=vals,n=len(y),level_positive=np.mean(y.mean(1)>0))
            records[k]=rec
            print(mode,k,*(round(vals[name]["gain"],2)for name in
                 ("full","no_trend","reverse_trend","even","odd","no_rate","no_current","opposite")),flush=True)
        doc[mode]=dict(gamma=gamma,records=records,sources=names,order=keys)
    with out.open("x",encoding="utf8")as f:json.dump(doc,f,allow_nan=False)

if __name__=="__main__":main(*map(Path,sys.argv[1:]))
