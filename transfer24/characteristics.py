"""A conditional two-way delay line on a four by ten strip.

Fit incoming and outgoing transfer coefficients in each horizontal
frequency band, jointly with a forcing field. The coordinate marked
'incoming' at one point is the 'outgoing' side of the opposite face.
No hidden value is fed back during training. Everything is unrolled
from external readings. Reverse and single-site controls are included.
"""
from pathlib import Path
from functools import lru_cache
import sys,time
import numpy as np
from . import relay as T, harmonic as H, resolution as R
I,C,B = T.I,H.A.CORE,H.B
N,S = I.N,I.S

WIDTH = 176
SIZE = 160+40*5
ARMS = ("Free","Fixed","Drift","TwoWay","Wrong","Reverse","Exchange","Balanced",
        "OneWay","NoFlow","Instant","Identity","Bands","Sparse",
        "Independent","Standing","Incoming","Outgoing","Symmetric","Scrambled","Backward")


@lru_cache(None)
def delay(arm):
    # A row selects a single donor. Center the inward stencil on
    # each face. Unseen sites beyond the inner strip are projected
    # onto the closest site. All powers are exact directed shifts.
    if arm not in ARMS:
        raise ValueError(arm)
    x = np.arange(10)
    j = np.where(x<5,1,-1)
    p = np.eye(10,dtype="f4")
    if arm in ("Wrong","Scrambled"):
        x = np.array([6,9,5,1,3,7,0,4,8,2])
    if arm in ("Standing","Identity"):
        j = j*0
    r = -1 if arm in ("Reverse","Outgoing") else 1
    offsets = np.stack([x,x-r*j,x-2*r*j,x+r*j,x+2*r*j])
    return p[offsets.clip(0,9)]


@lru_cache(None)
def filters(arm):
    m = np.eye(4,dtype="f4")
    if arm in ("Bands","Balanced","Exchange","Incoming","Outgoing","Symmetric",
               "Standing","Scrambled","Backward"):
        m = H.basis().T.astype("f4")
    return m


def schema(arm):
    enabled = np.ones(5,"f4")
    if arm in ("Fixed","NoFlow","Identity"):
        enabled[1:] = 0.
    if arm in ("OneWay","Reverse","Incoming","Outgoing"):
        enabled[3:] = 0.
    scale = np.array([.31,.43,.32,.43,.32],"f4")
    offset = np.array([.41,.09,.04,.09,.04],"f4")
    if arm=="Fixed":
        enabled[:] = 0.
    if arm=="Instant":
        offset *= 0.
    if arm=="Sparse":
        scale *= 1.5
    if arm=="NoFlow":
        offset[1:] = 0.
    if arm=="Standing":
        # A depth-local recurrence with all channels live.
        offset[:] = np.array([.67,0.,0.,0.,0.],"f4")
        scale *= .72
    if arm in ("Incoming","Outgoing"):
        offset[:] = np.array([.41,.18,.08,0.,0.],"f4")
    return enabled*scale,offset


def link(v,arm):
    n = len(v)
    if arm in ("Free","Independent"):
        def rev(g):
            p = np.zeros_like(v)
            p[:,:160] = g
            return p
        return v[:,:160],rev
    basis = filters(arm)
    reverse = arm in ("Exchange","Backward")
    origin = v[:,:160].reshape(n,4,4,10)
    if reverse:
        origin = origin[:,::-1]
    source = basis@origin
    gains,bias = schema(arm)
    h = np.tanh(v[:,160:].reshape(n,4,10,5))
    coeff = bias+h*gains
    # Donor indices are constant in time, propagation amplitudes
    # are shared over three time steps but vary by sample and depth.
    step = np.einsum("nxdp,pds->nxds",coeff,delay(arm),optimize=True)
    alpha = .37 if arm=="Instant" else 1.
    beta = .38 if arm in ("Balanced","Standing","Incoming","Outgoing","Symmetric",
                            "Scrambled","Backward") else .72
    if arm=="Sparse":
        beta = .44
    y = [source[:,0]]
    for i in range(1,4):
        y.append(beta*source[:,i]+alpha*(step@y[i-1][...,None])[...,0])
    state = np.stack(y,1)
    z = basis.T@state
    if reverse:
        z = z[:,::-1]
    def rev(g):
        err = g.reshape(n,4,4,10)
        if reverse:
            err = err[:,::-1]
        err = basis@err
        grad = np.empty_like(source)
        ds = np.zeros_like(step)
        t = err[:,3]
        for i in (3,2,1):
            grad[:,i] = beta*t
            ds += alpha*t[...,None]*state[:,i-1,:,None,:]
            t = err[:,i-1]+alpha*(step.swapaxes(-2,-1)@t[...,None])[...,0]
        grad[:,0] = t
        grad = basis.T@grad
        if reverse:
            grad = grad[:,::-1]
        dc = np.einsum("nxds,pds->nxdp",ds,delay(arm),optimize=True)
        dc *= gains*(1.-h**2)
        return np.column_stack([grad.reshape(n,160),dc.reshape(n,-1)])
    return z.reshape(n,160),rev


def forward(model,x,hidden=None):
    net,mode,arm,mu,sd = model
    if hidden is None:
        hidden = np.zeros(x.shape,bool)
    raw,s,lev = I.design(x,np.broadcast_to(hidden,x.shape),mode)
    u = net.predict((raw-mu)/sd)[0]
    h,_ = link(u,arm)
    return h*s


def orbit(model,x):
    values = [forward(model,x)]
    for pos,r,sign in I.mirrors(model[1])[1:]:
        t = x[:,pos.clip(0)]
        h = forward(model,t if sign>0 else 1.-t,pos<0)
        values.append(h[:,r]*sign)
    return np.stack(values,1)


def estimate(d,dev,mode,arm,seed,steps=4096,width=WIDTH,depth=3,b=96,rate=.002,cap=300.):
    tick = time.process_time()
    rng = np.random.default_rng(seed+81275)
    x,_ = S.read(d,S.indices(4096,len(d),rng),mode)
    u,_,_ = I.design(x,I.mixture(mode,rng,len(x),"Recover"),mode)
    mu,sd = N.statistics(u)
    sd = sd.clip(.3)
    net = N.Signal([len(mu)]+[width]*depth+[SIZE],np.random.default_rng(seed))
    model = net,mode,arm,mu,sd
    logs = []
    best = np.inf
    for i in range(1,steps+1):
        x,_,z = S.read(d,S.indices(b,len(d),rng),mode,True)
        obs,s,lev = I.design(x,I.mixture(mode,rng,len(x),"Drop"),mode)
        y = (z.reshape(b,160)/s).clip(-3.,3.)
        a,t = net.predict((obs-mu)/sd)
        p,back = link(a,arm)
        cost,g = N.loss_and_grad(y,p)
        loss,w = N.loss_and_grad(y[:,C],p[:,C])
        g *= .32
        g[:,C] += w
        lr = rate*(.09+.91*.5*(1.+np.cos(np.pi*i/steps)))
        net.update(t,back(g),lr)
        if i%256==0 or i==steps:
            h = forward(model,dev[0])
            r = float(B.rms(h[:,C]-dev[1]).mean())
            if not np.isfinite(r+loss+cost):
                raise FloatingPointError("dev")
            if r<best:
                best,chosen,weights = r,i,[v.copy()for v in net.params]
            cpu = time.process_time()-tick
            logs.append([i,r,cpu])
            if cpu>cap:
                raise TimeoutError((arm,i,cpu))
    net.params = weights
    return model,chosen,logs


def trial(root,mode,arms,steps,seed):
    d = I.materialize(root/"training",256)
    dev = I.sample(root/"training","dev",mode)
    x,y,_ = I.sample(root/"training","check",mode)
    for arm in arms:
        m,k,log = estimate(d,dev,mode,arm,seed,steps)
        a = orbit(m,x).mean(1)[:,C]
        v = [R.table(y[q],a[q])[:6]for q in (slice(None),slice(256,None))]
        print(mode,arm,k,round(log[-1][2],2),*np.round(np.hstack(v),3),flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),sys.argv[2],sys.argv[5:]or ARMS,int(sys.argv[3]),int(sys.argv[4]))
