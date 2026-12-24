"""Reconstruct a family of transported profiles under unresolved flux.

A differentiable shift of the *interior response* is fitted only from
simulated values. The receiver distribution starts at the last observed
time. Subgrid detail, coherent transport and residual source are distinct.
The supervised labels use four consecutive field differences on a strip
which includes both fronts and the deep core.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import sys,time
from . import signal as N, shifts as S, sets as K
B = K.B
CORE = np.arange(160).reshape(4,4,10)[-1,:,3:7].ravel()
ARMS = ("Direct","Joint","Frozen","Linear","Displace","Reversed","Free","Slip","Drift")


def local(f):
    # Four horizontal coordinates and ten vertical. One slope per pixel.
    p = f.reshape(-1,4,10)
    left = np.concatenate([p[:,:,:1],p[:,:,:-1]],axis=2)
    right = np.concatenate([p[:,:,1:],p[:,:,-1:]],axis=2)
    return left,right


@lru_cache(None)
def neighboring():
    a = np.eye(40,dtype="f4").reshape(40,4,10)
    left,right = local(a)
    g = ((right-left)*.5).reshape(40,40)
    h = ((right+left)*.5-a).reshape(40,40)
    x = np.concatenate([a[:,:1],a[:,:-1]],axis=1)
    y = np.concatenate([a[:,1:],a[:,-1:]],axis=1)
    side = (.5*(y-x)).reshape(40,40)
    return g,h,side


def transport(p,arm):
    if arm=="Direct":
        return p,lambda g:g
    if arm=="Joint":
        return p,lambda g:g
    if arm=="Linear":
        parts = p.reshape(len(p),4,40)
        initial,slope,curve,third = parts.transpose(1,0,2)
        basis = np.array([[1.,-1.,1.,-.5],[1.,0.,0.,0.],
                          [1.,1.,1.,.5],[1.,2.,4.,2.]],dtype="f4")
        return (basis@parts).reshape(len(p),160),lambda g:(basis.T@g.reshape(-1,4,40)).reshape(len(p),160)
    # Multiscale transport recurrence. A latent velocity moves the last
    # hidden increment. A local innovation accounts for unresolved forcing.
    h,a,v,w = np.split(p,4,axis=1)
    gx,diff,side = neighboring()
    sv,sw = np.tanh(v),np.tanh(w)
    speed,across = 1.5*sv,.42*sw
    alpha = -.65 if arm=="Reversed" else .65
    if arm=="Slip":
        alpha = 1.15
    if arm=="Frozen":
        alpha = 0.
    if arm=="Drift":
        alpha = .35
    curv = .23 if arm=="Free" else .60
    def step(x):
        grad,lap,ix = x@gx,x@diff,x@side
        out = .94*x+alpha*(-speed*grad-across*ix+curv*speed**2*lap)+.64*a
        def back(d):
            da = .64*d
            dv = d*alpha*(-grad+2.*curv*speed*lap)*1.5*(1.-sv**2)
            dw = -d*alpha*ix*.42*(1.-sw**2)
            dh = .94*d+alpha*((-d*speed)@gx.T+(d*curv*speed**2)@diff.T+(-d*across)@side.T)
            return dh,da,dv,dw
        return out,back
    x,b0 = step(h)
    y,b1 = step(x)
    z,b2 = step(y)
    def back(g):
        g0,g1,g2,g3 = np.split(g,4,axis=1)
        d,a2,v2,w2 = b2(g3)
        d,a1,v1,w1 = b1(g2+d)
        d,a0,v0,w0 = b0(g1+d)
        return np.column_stack([d+g0,a0+a1+a2,v0+v1+v2,w0+w1+w2])
    return np.column_stack([h,x,y,z]),back


def loss(y,v,arm,lift=.32):
    if arm=="Direct":
        return N.loss_and_grad(v[:,CORE],y)
    c,g = N.loss_and_grad(v[:,CORE],y[:,CORE])
    a,b = N.loss_and_grad(v,y)
    grad = lift*b
    grad[:,CORE] += g
    return c+lift*a,grad


def metrics(f,y):
    n = len(y)
    u = f.reshape(n,4,4,10)
    target = y.reshape(n,4,4,10)
    def skill(i,j):
        return 100.*(1.-np.mean((i-j)**2)/np.mean(j*j))
    def project(a):
        # Each profile has four consecutive increments.
        q = a[:,0]-a[:,2]+1j*(a[:,3]-a[:,1])
        return np.concatenate([q[:,:,:5],q[:,:,::-1][:,:,:5]],axis=1)
    def decomposition(v):
        z = v[:,-1,:,3:7]
        m = z.mean((1,2),keepdims=True)
        return m,z-m
    def align(p,q):
        a = p[:,:,-1]*np.conj(p[:,:,0])
        b = q[:,:,-1]*np.conj(q[:,:,0])
        power = np.abs(q[:,:,-1])**2
        cos = np.real(a*np.conj(b))/np.maximum(1.e-20,np.abs(a)*np.abs(b))
        return (power*cos).sum()/power.sum()
    q,r = project(u),project(target)
    a,b = decomposition(u)
    c,d = decomposition(target)
    gain = B.status(y[:,CORE],f[:,CORE])["gain"]
    depth = 100.*(1.-np.mean(np.abs(q-r)**2,axis=(0,1))/np.mean(np.abs(r)**2,axis=(0,1)))
    return [gain,skill(a,c),skill(b,d),depth[0],depth[-1],align(q,r)]


def run_one(train,dev,mode,arm,seed,cap,kind="Differences",fixed=2048,width=160,
            depth=3,rate=.0018,batch=128,lift=.32):
    begin = time.process_time()
    rng = np.random.default_rng(seed+3105997)
    f,s = S.design(train,mode,kind,seed)
    net = N.Signal([len(f)]+[width]*depth+([16] if arm=="Direct" else [160]),np.random.default_rng(seed))
    x0,_,v0 = dev
    z,t = S.matrix(x0,mode,kind)
    z = (z-f)/s
    target = v0.reshape(-1,160)
    def forecast():
        p,_ = net.predict(z)
        a,_ = transport(p,arm)
        if arm=="Direct":
            u = np.zeros_like(target)
            u[:,CORE] = a*t
            return u
        return a*t
    elapsed = 0.
    best = -np.inf
    restore = None
    equal = None
    for step in range(1,200000):
        raw,_,v = S.read(train,S.indices(batch,len(train),rng),mode,dense=True)
        a,scale = S.matrix(raw,mode,kind)
        p,ctx = net.predict((a-f)/s)
        y,back = transport(p,arm)
        cost,g = loss(y,(v.reshape(batch,160)/scale).clip(-3.,3.),arm,lift=lift)
        phase = 0. if step<=fixed else min(1.,(elapsed-stop)/(cap-stop))
        lr = rate*(.08+.92*.5*(1.+np.cos(np.pi*phase)))
        net.update(ctx,back(g),lr)
        if not step%64:
            q = forecast()
            gain = B.status(target[:,CORE],q[:,CORE])["gain"]
            elapsed = time.process_time()-begin
            if not np.isfinite(cost+gain):
                raise FloatingPointError(arm)
            if elapsed>cap:
                break
            if step==fixed:
                equal = q.copy()
                stop = elapsed
            if gain>best:
                best,chosen,restore = gain,step,q.copy()
    if equal is None or restore is None:
        raise RuntimeError((arm,elapsed,step))
    rows = [metrics(e,target) for e in (equal,restore)]
    if arm=="Direct":
        for row in rows:
            row[3:] = [np.nan]*3
    return (step-64,chosen,stop,elapsed),rows


def test(root,mode,seed,cap,arms):
    d = S.samples(root,"dev")
    dev = S.read(d,S.indices(4*len(d),len(d),None,False),mode,dense=True)
    train = S.samples(root,"fit")
    for arm in arms:
        stats,val = run_one(train,dev,mode,arm,seed,cap)
        print(mode,arm,seed,np.round(stats,3),np.round(val,3),flush=True)


if __name__=="__main__":
    test(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),sys.argv[5:])
