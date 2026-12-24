"""Fit distributions over hidden *trajectories*, not just one inferred shift.

The generator uses an energy score on the full path and a separate target
risk. The ensemble members have equal capacity. A feature of each sample
is its predicted change on a strip. Real labels include no velocities.
"""
from pathlib import Path
import sys,time
import numpy as np
from . import advection as A, shifts as S, signal as N, volume as V
B = A.B
WIDTH = 4
FOLDS = ("fit","dev","cal","check")


def fine_ids(fold,count=256):
    # Four simulations sharing a smooth background are a single unit.
    # Balance each resolution and retain whole groups in each fold.
    pair = np.arange(count)//2
    labels = np.select([pair%16<2,pair%16<4,pair%16<6],[1,2,3],default=0)
    return np.arange(count)[labels==FOLDS.index(fold)]


def fine(path,fold,count=256,flux=False):
    groups = fine_ids(fold,count)
    f = np.empty((len(groups)*4,100,20,20),"f4")
    vel = np.empty((len(groups)*4,100,4,12,12),"f2") if flux else None
    for j,i in enumerate(groups):
        with np.load(path/"fine"/f"draw{i:05d}.npz",allow_pickle=False)as q:
            if int(q["seed"])!=V.BASE+7351*i:
                raise ValueError(i)
            f[4*j:4*j+4] = q["trajectory"]
            if flux:
                vel[4*j:4*j+4] = q["flux"]
    return (f,vel) if flux else f


def validation(d,mode,offsets=(0,)):
    items = []
    for dx in offsets:
        i = S.indices(4*len(d),len(d),None,False)
        i[:,2] = dx
        items.append(S.read(d,i,mode,True))
    return tuple(np.concatenate(q)for q in zip(*items))


def score(q,y,spread=.88):
    # Energy score for a discrete law. Include the zero self-pairs:
    # this is the empirical measure that will actually be deployed.
    n,k,d = q.shape
    z = q-y[:,None]
    r = np.sqrt(np.mean(z*z,axis=-1)+1.e-6)
    g = z/r[...,None]/(d*k*n)
    loss = r.mean()
    if spread==0.:
        return loss,g
    # Norm expansion avoids quadratic memory growth in the trajectory width.
    dot = q@q.swapaxes(1,2)/d
    a = np.diagonal(dot,axis1=1,axis2=2)
    dist = np.sqrt((a[:,:,None]+a[:,None,:]-2.*dot).clip(0.)+1.e-6)
    inv = 1./dist
    idx = np.arange(k)
    inv[:,idx,idx] = 0.
    loss -= .5*spread*dist.mean()
    g -= spread*(q*inv.sum(2)[:,:,None]-inv@q)/(k*k*d*n)
    return loss,g


def loss(q,y,arm):
    if arm=="Joint":
        a,g = A.loss(q[:,0],y,"Joint")
        return a,g[:,None]
    k = q.shape[1]
    terms = dict(Collapse=(0.,.32),Energy=(1.,.32),Focus=(.73,.48),
                 Distribution=(1.,1.),Multi=(.94,.62))
    spread,lift = terms[arm]
    a,g = score(q,y,spread)
    b,h = score(q[:,:,A.CORE],y[:,A.CORE],spread)
    m = q.mean(1)
    c,r = N.loss_and_grad(y[:,A.CORE],m[:,A.CORE])
    d = .33 if arm!="Distribution" else .02
    if arm=="Multi":
        # A paired low/high split in addition to the profile score.
        u = q.reshape(len(q),k,4,4,10)
        target = y.reshape(len(y),4,4,10)
        low = u.mean(3,keepdims=True)
        core = target.mean(2,keepdims=True)
        t,v = score(low.reshape(len(q),k,-1),core.reshape(len(q),-1),spread)
        e,w = score((u-low).reshape(q.shape),(target-core).reshape(y.shape),spread)
        w = w.reshape(u.shape)
        a = a+.5*(t+e)
        g = g+.5*(v.reshape(low.shape)*.25+w-w.mean(3,keepdims=True)).reshape(g.shape)
    g *= lift
    g[:,:,A.CORE] += h+d*r[:,None]/k
    return lift*a+b+d*c,g


def infer(model,x):
    net,f,s,mode,kind,k = model
    a,t = S.matrix(x,mode,kind)
    u = (a-f)/s
    p = net.predict(u)[0]
    return p.reshape(len(x),k,160)*t[:,None]


def metrics(y,q):
    a = q.mean(1)
    result = A.metrics(a,y)
    spread = np.sqrt(((q-a[:,None])**2).mean()/np.mean((a-y)**2))
    return np.round([*result,spread],4)


def fit(data,dev,mode,arm,seed,cap=45.,fixed=1024,kind="Differences",
        width=128,depth=3,rate=.0019,batch=96):
    begin = time.process_time()
    k = 1 if arm=="Joint" else WIDTH
    f,s = S.design(data,mode,kind,seed)
    net = N.Signal([len(f)]+[width]*depth+[160*k],np.random.default_rng(seed))
    model = net,f,s,mode,kind,k
    rng = np.random.default_rng(seed+3105997)
    best = -np.inf
    first = restore = None
    for j in range(1,200000):
        rows = S.indices(batch,len(data),rng)
        x,_,v = S.read(data,rows,mode,dense=True)
        a,scale = S.matrix(x,mode,kind)
        p,ctx = net.predict((a-f)/s)
        cost,g = loss(p.reshape(batch,k,160),(v.reshape(batch,160)/scale).clip(-3.,3.),arm)
        phase = 0. if j<=fixed else min(1.,(elapsed-stop)/(cap-stop))
        lr = rate*(.08+.92*.5*(1.+np.cos(np.pi*phase)))
        net.update(ctx,g.reshape(p.shape),lr)
        if not j%64:
            h = infer(model,dev[0]).mean(1)
            gain = B.status(dev[1],h[:,A.CORE])["gain"]
            elapsed = time.process_time()-begin
            if not np.isfinite(gain+cost):
                raise FloatingPointError((j,arm))
            if elapsed>cap:
                break
            if j==fixed:
                first = [p.copy()for p in net.params]
                stop = elapsed
            if gain>best:
                best,chosen,restore = gain,j,[p.copy()for p in net.params]
    if first is None:
        raise RuntimeError((arm,elapsed,j))
    net.params = restore
    return model,first,[chosen,j-64,stop,elapsed]


def experiment(path,mode,cap,seed,arms):
    # Train entirely on the 2,048-start coarse simulations. Compare
    # to a small development-only sample from two new resolutions.
    dev = validation(S.samples(path,"dev"),mode)
    ext = validation(fine(path,"dev",64),mode)
    from .disk import materialize
    v = materialize(path)
    for arm in arms:
        model,first,stats = fit(v,dev,mode,arm,seed,cap)
        net = model[0]
        print(mode,arm,np.round(stats,3),flush=True)
        for tag in ("time","step"):
            if tag=="step":
                net.params = first
            result = [metrics(t[2].reshape(-1,160),infer(model,t[0])) for t in (dev,ext)]
            print(tag,*result,flush=True)


if __name__=="__main__":
    experiment(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),sys.argv[5:])
