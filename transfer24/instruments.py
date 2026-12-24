"""Learn counterfactual trace-to-path corrections from simulated movies.

A path is defined on a strip of the unobserved volume, four increments,
four receiver positions and ten depths. The projected observation graph
and its signal normalization use only the surviving measurements.
"""
from functools import lru_cache
from pathlib import Path
import time,sys
import numpy as np
from . import shifts as S, particles as T, signal as N, advection as A
from .disk import materialize
B = S.B
SEED = 248944
NR = 6


@lru_cache(None)
def removals(mode):
    # Keep pilot fixed. Each other receiver is omitted exactly once.
    # Inward-normal, opposite normal, and lateral readouts are separated.
    x,z,t = S.grid(mode)[:3]
    old = t < -1
    side = np.where((x==4)|(x==15),2,(z>9).astype(int))
    label = 3*old.astype(int)+side
    groups = [np.flatnonzero((label==k)&(np.arange(75)>=16))for k in range(NR)]
    # One short layout has no old lateral receivers. Split the largest
    # group without reference to samples, preserving the partition.
    for j,idx in enumerate(groups):
        if not len(idx):
            h = int(np.argmax(list(map(len,groups))))
            groups[j],groups[h] = np.array_split(groups[h],2)
    return tuple(groups)


@lru_cache(None)
def mirrors(mode):
    # Apply the exact symmetry on the common support. Asymmetric sites
    # are masked and the model is told which were suppressed.
    xs = []
    for j,(g,c,s) in enumerate(S.T.views(mode)):
        f = np.arange(160).reshape(4,4,10)
        if j in (1,3):
            f = f[:,::-1]
        if j in (2,3):
            f = f[:,:,::-1]
        if not np.array_equal(f.ravel()[A.CORE],A.CORE[c]):
            raise ArithmeticError("group convention")
        if s!=(1 if j<2 else -1):
            raise ValueError("parity")
        xs.append((g,f.ravel(),s))
    return tuple(xs)


def mask(mode):
    a = np.zeros((NR+2,75),bool)
    for j,g in enumerate(removals(mode)):
        a[j+1,g] = True
    # Additional asymmetry omissions are drawn separately at training.
    a[-1,16:] = True
    return a


def design(x,hidden,mode):
    # Exactly zero dependence on every dropped reading, including the
    # scale. An input of all zeros signals no measured variation.
    keep = (~hidden).astype("f4")
    raw = np.where(hidden,np.float32(0.),x)
    lev = raw.sum(1,keepdims=True)/keep.sum(1,keepdims=True).clip(1.)
    z = (raw-lev)*keep
    t = np.sqrt((z*z).sum(1,keepdims=True)/keep.sum(1,keepdims=True).clip(1.)).clip(1.e-7)
    z = z/t
    a,b,c = S.geometry(mode)
    d = (z[:,a]-z[:,b])*keep[:,a]*keep[:,b]
    # Append absolute information on the retained mean relative to .5.
    # Nominal units are explicitly a simulator prior.
    X = np.column_stack([z,*(d[:,c==j]for j in range(3)),.75*(1.-keep),
                         np.arcsinh((lev-.5)/t),np.log(t)])
    return np.ascontiguousarray(X,dtype="f4"),t,lev


def read(model,x,hide=None):
    net,mode,mu,sd = model
    hidden = np.zeros(x.shape,bool) if hide is None else np.broadcast_to(hide,x.shape)
    a,s,b = design(x,hidden,mode)
    h,_ = net.predict((a-mu)/sd)
    return h[:,:160]*s,h[:,160:]*s+b


def reconstruct(model,x,kind="Full"):
    mode = model[1]
    h,g = read(model,x)
    if kind=="Full":
        return h
    vals = [h]
    for u,r,s in mirrors(mode)[1:]:
        t = x[:,u.clip(0)]
        y = t if s==1 else 1.-t
        w,_ = read(model,y,u<0)
        vals.append(w[:,r]*s)
    m = np.stack(vals,1)
    if kind=="Orbit":
        return m
    if kind!="Set":
        raise ValueError(kind)
    v,p = [],[]
    for hide in mask(mode)[1:]:
        b,j = read(model,x,hide)
        v.append(b)
        p.append(np.where(hide,j,x))
    return dict(orbit=m,held=np.stack(v,1),test=np.stack(p,1),copy=g)


def scaled_error(pred,actual,w):
    err = pred-actual
    rms = np.sqrt((w*err**2).sum(1,keepdims=True)+1.e-5)
    return rms.mean(),err*w/(len(err)*rms)


def objective(pred,z,x,hidden,arm):
    u = pred[:,:160]
    y = z[:,A.CORE]
    v = u[:,A.CORE]
    # The receiver reconstruction is supervised only on withheld values.
    w = hidden.astype("f4")
    w /= w.sum(1,keepdims=True).clip(1.)
    a,g = scaled_error(pred[:,160:],x,w)
    b,t = N.loss_and_grad(y,v)
    err,h = N.loss_and_grad(z,u)
    scale = {"Direct":0.,"Profile":.32,"Drop":.32,"Recover":.32,"Couple":.32}[arm]
    h *= scale
    h[:,A.CORE] += t
    b += scale*err
    if arm=="Couple":
        # Learn transfer from a displaced ray by scoring low and high
        # spatial scales on the complete path, including temporal slope.
        center = (u-z).reshape(-1,4,4,10)
        def norm(f):
            v = f.reshape(len(f),-1)
            r,p = N.loss_and_grad(np.zeros_like(v),v)
            return r,p.reshape(f.shape)
        low = center.mean(2,keepdims=True)
        d = np.diff(center,axis=1)
        l,r = norm(low)
        k,t = norm(center-low)
        j,o = norm(d)
        p = .16*(r*.25+(t-t.mean(2,keepdims=True))*.5)
        p[:,:-1] -= o*.08
        p[:,1:] += o*.08
        b += .16*l+.08*(k+j)
        h += p.reshape(h.shape)
    strength = .24 if arm in ("Recover","Couple") else 0.
    return b+strength*a,np.column_stack([h,g*strength])


def mixture(mode,rng,n,arm):
    m = mask(mode)
    if arm in ("Profile","Direct"):
        return np.zeros((n,75),bool)
    v = rng.random(n)
    idx = rng.integers(1,len(m)-1,n)
    idx[v<.57] = 0
    idx[v>.96] = NR+1
    h = m[idx]
    for j,(g,r,s) in enumerate(mirrors(mode)[1:]):
        h[(v>=(.43+j*.04))&(v<(.47+j*.04))] = g<0
    return h


def estimate(data,dev,mode,arm,seed,steps=6144,width=160,depth=3,batch=96,rate=.0021,cap=150.):
    begin = time.process_time()
    rng = np.random.default_rng(seed+81275)
    x,_ = S.read(data,S.indices(4096,len(data),rng),mode)
    hidden = mixture(mode,rng,len(x),"Recover")
    X,t,lev = design(x,hidden,mode)
    mu,sd = N.statistics(X)
    sd = sd.clip(.3)
    net = N.Signal([len(mu)]+[width]*depth+[235],np.random.default_rng(seed))
    model = (net,mode,mu,sd)
    best = np.inf
    logs = []
    for i in range(1,steps+1):
        idx = S.indices(batch,len(data),rng)
        x,_,v = S.read(data,idx,mode,True)
        h = mixture(mode,rng,len(x),arm)
        u,s,lev = design(x,h,mode)
        z = (v.reshape(len(x),160)/s).clip(-3.,3.)
        pred,ctx = net.predict((u-mu)/sd)
        cost,g = objective(pred,z,((x-lev)/s).clip(-5.,5.),h,arm)
        lr = rate*(.09+.91*.5*(1.+np.cos(np.pi*(i/steps))))
        net.update(ctx,g,lr)
        if i%256==0 or i==steps:
            p = reconstruct(model,dev[0])
            r = float(B.rms(p[:,A.CORE]-dev[1]).mean())
            if not np.isfinite(r+cost):
                raise FloatingPointError("dev")
            if r<best:
                best,chosen,weights = r,i,[v.copy()for v in net.params]
            cpu = time.process_time()-begin
            logs.append([i,r,cpu])
            if cpu>cap:
                raise TimeoutError((arm,i,cpu))
    net.params = weights
    return model,chosen,logs


def sample(path,fold,mode,n=256,offsets=(0,)):
    return tuple(np.concatenate(z)for z in zip(*[T.validation(w,mode,offsets)for w in
                                                 (S.samples(path,fold),T.fine(path,fold,n))]))


def trial(path,mode,n,steps,arms):
    data = materialize(path,n)
    dev = sample(path,"dev",mode,n)
    x,y,v = sample(path,"cal",mode,n)
    for arm in arms:
        model,j,log = estimate(data,dev,mode,arm,SEED,steps=steps)
        u = reconstruct(model,x,"Set")
        orbit = u["orbit"]
        vals = [orbit[:,0],orbit.mean(1),u["held"][:,:NR].mean(1),u["held"][:,NR]]
        report = []
        for p in vals:
            report.extend(B.status(y[l],p[l][:,A.CORE])["gain"] for l in (slice(384),slice(384,None)))
        print(mode,arm,j,round(log[-1][-1],2),*np.round(report,3),flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5:])
