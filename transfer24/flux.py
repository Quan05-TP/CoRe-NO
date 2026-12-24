"""Multiscale supervision from unresolved heat transport.

Only the simulator exposes velocities and their subcell correlations.
The test map is a function of a single 75-vector. Use consistent signs
under both reflections. Simulating the labels at the displayed resolution
would destroy the subcell covariance.
"""
from pathlib import Path
import sys, time
import numpy as np
from . import particles as T, advection as A, shifts as S, signal as N
B = S.B

ARMS = ("Direct","Joint","Velocity","Covariance","Transport","Averaged","Unrelated","Recurrent")


def read_flux(velocity,idx):
    # Velocity is stored on the native 12 by 12 central subgrid only.
    # Restrict shifts accordingly. No periodic extension on this patch.
    r,t,origin,fx,fz = idx.T
    i = np.arange(8,12)
    j = np.arange(5,15)
    a = origin[:,None]+np.where(fx[:,None],19-i,i)-4
    b = np.where(fz[:,None],19-j,j)-4
    if np.any((a<0)|(a>=12)) or np.any((b<0)|(b>=12)):
        raise ValueError("shift outside labeled strip")
    h = velocity[r[:,None,None,None],t[:,None,None,None],np.arange(4)[None,:,None,None],
                 a[:,None,:,None],b[:,None,None,:]].astype("f4")
    # Vertical symmetry changes b to 1-b. The two covariances
    # transform as (-1)^fz times their velocity component.
    x = (1-2*fx).astype("f4")
    z = (1-2*fz).astype("f4")
    parity = np.stack([x,z,x*z,np.ones_like(x)],1)
    return h*parity[:,:,None,None]


def mix(rng,n,d,k):
    # Match the common data and labels across the auxiliary objectives.
    # Exactly half the cases are drawn from each resolution group.
    a = S.indices(n//2,len(d),rng)
    b = S.indices(n//2,len(k),rng)
    b[:,2] = rng.integers(-4,5,len(b))
    return a,b


def batch(d,k,flow,s,mode):
    i,j = s
    u,v = S.read(d,i,mode,True),S.read(k,j,mode,True)
    x,y,z = [np.concatenate(r)for r in zip(u,v)]
    return x,y,z,read_flux(flow,j)


def auxiliary(g,arm):
    # Typical velocities are .1. Subcell covariance has smaller units.
    a = np.array([.19,.19,.0022,.0022],dtype="f4")
    h = g/a[None,:,None,None]
    if arm=="Velocity":
        h[:,2:] = 0.
    if arm=="Covariance":
        h[:,:2] = 0.
    if arm=="Unrelated":
        h = np.roll(h,1,axis=0)
    if arm=="Averaged":
        # Suppress local variation, preserving the integrated signal.
        h = np.broadcast_to(h.mean(2,keepdims=True),h.shape)
    return h.reshape(-1,160).clip(-3.,3.)


def error(y,q,arm):
    if arm=="Recurrent":
        return A.transport(q,"Displace")
    return q,lambda g:g


def fit(d,k,u,dev,mode,arm,seed,cap,fixed=1024,b=96,width=144,depth=3,
        rate=.0018,rho=.065,kind="Differences"):
    tic = time.process_time()
    rng = np.random.default_rng(seed+3105997)
    q = np.random.default_rng(seed+72124)
    a,j = mix(q,4096,d,k)
    raw = np.concatenate([S.read(v,i,mode)[0] for v,i in zip((d,k),(a,j))])
    f,s = N.statistics(S.matrix(raw,mode,kind)[0])
    dec = 16 if arm=="Direct" else (160 if arm=="Joint" else 320)
    net = N.Signal([len(f)]+[width]*depth+[dec],np.random.default_rng(seed))
    def predict(raw):
        a,t = S.matrix(raw,mode,kind)
        r = net.predict((a-f)/s)[0]
        if arm=="Direct":
            y = r
        else:
            y = error(None,r[:,:160],arm)[0][:,A.CORE]
        return y*t
    best = -np.inf
    first = None
    for step in range(1,200000):
        raw,y,z,w = batch(d,k,u,mix(rng,b,d,k),mode)
        a,t = S.matrix(raw,mode,kind)
        r,ctx = net.predict((a-f)/s)
        obs = (z.reshape(b,160)/t).clip(-3.,3.)
        if arm=="Direct":
            c,g = N.loss_and_grad(obs[:,A.CORE],r)
        else:
            v,back = error(y,r[:,:160],arm)
            c,g = A.loss(v,obs,"Joint")
            g = back(g)
            if dec>160:
                cost,grad = N.loss_and_grad(auxiliary(w,arm),r[b//2:,160:])
                g = np.column_stack([g,np.zeros_like(g)])
                c += rho*cost
                g[b//2:,160:] = rho*grad
        phase = 0. if step<=fixed else min(1.,(elapsed-stop)/(cap-stop))
        lr = rate*(.08+.92*.5*(1.+np.cos(np.pi*phase)))
        net.update(ctx,g,lr)
        if step%64:
            continue
        a = predict(dev[0])
        quality = B.status(dev[1],a)["gain"]
        elapsed = time.process_time()-tic
        if not np.isfinite(c+quality):
            raise FloatingPointError((step,arm))
        if elapsed>cap:
            break
        if step==fixed:
            first = [p.copy()for p in net.params]
            stop = elapsed
        if quality>best:
            best = quality
            restore = [p.copy()for p in net.params]
            chosen = step
    if first is None:
        raise RuntimeError((step,elapsed,arm))
    net.params = restore
    return predict,net,first,[chosen,step-64,stop,elapsed]


def run(path,mode,limit,cap,seed,arms):
    from .disk import materialize
    # The first limit simulated draws are development material.
    dev = T.validation(S.samples(path,"dev"),mode)
    ext = T.validation(T.fine(path,"dev",limit),mode)
    k,u = T.fine(path,"fit",limit,True)
    d = materialize(path)
    for arm in arms:
        predict,net,first,trace = fit(d,k,u,dev,mode,arm,seed,cap)
        results = []
        for tag in ("time","step"):
            if tag=="step":
                net.params = first
            for s in (dev,ext):
                pred = predict(s[0])
                a = pred-pred.mean(1,keepdims=True)
                b = s[1]-s[1].mean(1,keepdims=True)
                results.extend([B.status(s[1],pred)["gain"],100.*(1.-np.mean((b-a)**2)/np.mean(b*b))])
        print(mode,arm,seed,np.round(trace,3),np.round(results,3),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),
        sys.argv[6:] or ARMS)
