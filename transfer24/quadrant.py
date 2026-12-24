"""Learning a shared map from incident changes to changes at depth.

Four reflected copies of a record have the same trained weights. An
asymmetric old sensor is either masked, or replaced by its own *later*
reported value. No synthetic sign change is applied to the actual query.
Only the orientation within the learner changes.
"""
from pathlib import Path
from functools import lru_cache
import sys,time
import numpy as np
from . import relay as T
I,B,C = T.I,T.B,T.I.A.CORE
S,N = I.S,I.N
WIDTH = 160
K = 40
ARMS = ("Quarter","Free","Filter","Flip","Displaced","Elastic","Strip","Detached")


@lru_cache(None)
def group(mode):
    g = B.geometry(mode)[0]
    h = I.mirrors(mode)
    flat = np.arange(160).reshape(4,4,10)[:,:2,:5].ravel()
    dest = np.stack([t[flat] for _,t,_ in h])
    if sorted(dest.ravel())!=list(range(160)):
        raise ArithmeticError("overlapping crops")
    reindex = np.argsort(dest.ravel())
    # Read incoming vertical signals at the most recent times and
    # corresponding horizontal positions, then one low-pass neighbor.
    index = {tuple(s):j for j,s in enumerate(g)}
    recent = [[index[x,4,t] for x in range(8,12)]for t in (-1,0)]
    if mode=="Twelve":
        old = [[index[x,4,t]for x in range(8,12)]for t in (-8,-4)]
    elif mode=="Thermal1Now":
        old = [[index[x,4,t]for x in range(8,12)]for t in (-3,-2)]
    else:
        raise ValueError(mode)
    return (np.stack([u for u,_,_ in h]),np.array([s for _,_,s in h],"f4"),
            dest,reindex,np.array(old+recent))


def pack(x,mode):
    pos,sign,dest,reindex,bands = group(mode)
    n = len(x)
    obs = np.where(sign[None,:,None]>0,x[:,pos.clip(0)],1.-x[:,pos.clip(0)])
    hidden = np.broadcast_to(pos<0,obs.shape)
    z,s,lev = I.design(obs.reshape(4*n,75),hidden.reshape(4*n,75),mode)
    # Normalize with a single common contract so the four quadrants
    # have equal status when assembled in physical coordinates.
    scale = x.std(1,keepdims=True).clip(1.e-7)
    ratio = s.reshape(n,4)/scale
    z = np.column_stack([z,np.log(ratio).ravel()])
    a = z[:,bands]*ratio.reshape(-1,1,1)
    e = np.diff(a,axis=1)
    # Native adjacent difference, differences at preceding times,
    # and a four-column low-pass reference.
    return z.astype("f4"),scale,(e,a)


def incoming(raw,kind):
    e,a = raw
    if kind=="Flip":
        e,a = e[:,:,::-1],a[:,:,::-1]
    h = np.stack([e[:,2],e[:,1],e[:,0],a[:,3],a[:,1]],1)
    v = h.mean(2,keepdims=True)
    d = h-v
    u = np.broadcast_to(v,h.shape)
    left = d[:,:,1:3]-d[:,:,:2]
    g = np.concatenate([u[:,:,:2],d[:,:,:2],left],1).transpose(0,2,1)
    return np.tanh(g*np.float32(.8)).astype("f4")


def outputs(pred,raw,arm):
    if arm in ("Quarter","Free","Strip"):
        return pred[:,:K],None
    z = incoming(raw,arm)
    # One carrier for each resolved spatio-temporal lag on the inner
    # 2 by 2. An optional homogeneous term absorbs sources. Compress
    # the rest of the strip independently, preserving auxiliary losses.
    u = pred[:,:K].copy()
    a = u.reshape(-1,4,2,5)[:,3,:,3:]
    inv = pred[:,K:K+60].reshape(-1,2,2,15)
    if arm=="Displaced":
        z = np.roll(z,1,axis=1)
    if arm=="Elastic":
        mult = np.tanh(inv)
        factor = 1.-mult**2
    else:
        mult = inv
        factor = 1.
    strength = np.float32(.48)
    v = strength*(z[:,:,None,:]*mult).sum(3)
    if arm=="Detached":
        a[:] = v
    else:
        a += v
    return u,(z,factor,strength)


def decode_grad(g,meta,shape,arm):
    out = np.zeros(shape,dtype="f4")
    out[:,:K] = g
    if meta is not None:
        z,factor,strength = meta
        a = g.reshape(-1,4,2,5)[:,3,:,3:]
        q = strength*a[:,:,:,None]*z[:,:,None,:]*factor
        out[:,K:K+60] = q.reshape(len(g),60)
        if arm=="Detached":
            out[:,:K].reshape(-1,4,2,5)[:,3,:,3:] = 0.
    return out


def join(y,mode):
    pos,sign,dest,reindex,bands = group(mode)
    u = y.reshape(-1,4,K)*sign[None,:,None]
    return np.ascontiguousarray(u.reshape(-1,160)[:,reindex])


def divide(y,mode):
    pos,sign,dest,reindex,bands = group(mode)
    a = y[:,dest]*sign[None,:,None]
    return np.ascontiguousarray(a.reshape(-1,K))


def infer(model,x):
    net,mode,arm,mu,sd = model
    z,scale,raw = pack(x.astype("f4",copy=False),mode)
    y = net.predict((z-mu)/sd)[0]
    u,_ = outputs(y,raw,arm)
    return join(u,mode)*scale


def loss(p,y,arm):
    b,t = N.loss_and_grad(y[:,C],p[:,C])
    if arm=="Quarter":
        g = np.zeros_like(p)
        g[:,C] = t
        return b,g
    a,g = N.loss_and_grad(y,p)
    r = .12 if arm=="Strip" else .32
    g *= r
    g[:,C] += t
    return b+r*a,g


def train(d,dev,mode,arm,seed,steps=4096,width=WIDTH,depth=3,batch=32,rate=.002,cap=300.):
    start = time.process_time()
    if arm not in ARMS:
        raise ValueError(arm)
    rng = np.random.default_rng(seed+34501)
    x,_ = S.read(d,S.indices(1536,len(d),rng),mode)
    z,_,_ = pack(x,mode)
    mu,sd = N.statistics(z)
    sd = sd.clip(.23)
    net = N.Signal([z.shape[1]]+[width]*depth+[100],np.random.default_rng(seed))
    model = net,mode,arm,mu,sd
    score = np.inf
    logs = []
    for i in range(1,steps+1):
        ind = S.indices(batch,len(d),rng)
        x,_,u = S.read(d,ind,mode,True)
        z,s,raw = pack(x,mode)
        y = (u.reshape(batch,160)/s).clip(-3.,3.)
        p,buf = net.predict((z-mu)/sd)
        a,meta = outputs(p,raw,arm)
        e,g = loss(join(a,mode),y,arm)
        j = decode_grad(divide(g,mode),meta,p.shape,arm)
        lr = rate*(.09+.91*.5*(1.+np.cos(np.pi*i/steps)))
        net.update(buf,j,lr)
        if not i%256 or i==steps:
            h = infer(model,dev[0])
            r = float(B.rms(dev[1]-h[:,C]).mean())
            if not np.isfinite(r+e):
                raise FloatingPointError("dev")
            if r<score:
                score,chosen,weights = r,i,[v.copy()for v in net.params]
            cpu = time.process_time()-start
            logs.append([i,r,cpu])
            if cpu>cap:
                raise TimeoutError((mode,arm,i,cpu))
    net.params = weights
    return model,chosen,logs


def compare(root,mode,arms,steps,seed):
    from . import resolution as R
    d = I.materialize(root/"training",256)
    dev = I.sample(root/"training","dev",mode)
    x,y,_ = I.sample(root/"training","check",mode)
    for arm in arms:
        m,k,log = train(d,dev,mode,arm,seed,steps)
        a = infer(m,x)[:,C]
        v = [R.table(y[q],a[q])[:6]for q in (slice(None),slice(256,None))]
        print(mode,arm,k,round(log[-1][2],2),*np.round(np.hstack(v),3),flush=True)


if __name__=="__main__":
    compare(Path(sys.argv[1]),sys.argv[2],sys.argv[5:]or ARMS,int(sys.argv[3]),int(sys.argv[4]))
