"""Draw translated receiver histories from simulations, outside the new cohort.

The vertical flip negates the temperature contrast. Horizontal shifts and
reflections are symmetries of the governing box, not necessarily of the
distribution of initial conditions. Use identical trajectories for every
reader. No neighboring history is visible at deployment.
"""
import json,time,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from . import signal as N, sets as S, thermal as T
B = S.B
FOLDS = tuple(S.SLICES)
BASE = 221453


@lru_cache(None)
def grid(mode):
    g = B.geometry(mode)[0]
    i,j,k = g.T
    p,q = np.indices((4,4)).reshape(2,16)+8
    m,n = np.indices((4,10)).reshape(2,40)
    return i,j,k,p,q,m+8,n+5


def samples(path,fold,small=False):
    """Keep data files contiguous. Only float32, about 287 MB for 1,792 runs."""
    idx = S.index(fold,"plate")
    idx = idx[:64] if small else idx
    buf = np.empty((len(idx)*4,100,20,20),dtype="<f4")
    for j,i in enumerate(idx):
        with np.load(path/"plate"/f"draw{i:05d}.npz",allow_pickle=False)as z:
            if int(z["seed"])!=87536489+1367*i:
                raise ValueError(i)
            buf[4*j:4*j+4] = z["trajectory"]
    return buf


def indices(q,n,r,train=True):
    if train:
        # Identity is not privileged in training. The last two columns
        # reflect independent swaps of x and z.
        return np.column_stack([r.integers(0,n,q),r.integers(13,98,q),
                               r.integers(0,20,q),r.integers(0,2,q),r.integers(0,2,q)])
    if q!=n*4:
        raise ValueError("evaluation size")
    return np.column_stack([np.repeat(np.arange(n),4),np.tile([17,42,67,92],n),
                            np.zeros((q,3),dtype=int)])


def read(trajectories,idx,mode,dense=False):
    i,j,k,p,q,m,n = grid(mode)
    r,t,origin,flip,rev = idx.T[:,:,None]
    shift = lambda x: (origin+np.where(flip,19-x,x))%20
    wall = lambda z:np.where(rev,19-z,z)
    raw = trajectories[r,t+k,shift(i),wall(j)]
    x = np.where(rev,1.-raw,raw)
    def update(a,b,time):
        ii,jj = shift(a),wall(b)
        y = trajectories[r,t+time,ii,jj]-trajectories[r,t+time-1,ii,jj]
        return np.where(rev,-y,y)
    y = update(p,q,2)
    if not dense:
        return x,y
    v = np.stack([update(m,n,tau) for tau in (-1,0,1,2)],1)
    return x,y,v.reshape(len(y),4,4,10)


@lru_cache(None)
def geometry(mode):
    # Canonical oriented sensor pairs along propagation-relevant axes.
    i,j,t = B.geometry(mode)[0].T
    pairs = []
    for r in range(75):
        for s in range(r):
            a,b,k = abs(i[r]-i[s]),abs(j[r]-j[s]),abs(t[r]-t[s])
            if a+b==0 and k<=4:
                pairs.append((r,s,0))
            if a==k==0 and b<=2:
                pairs.append((r,s,1))
            if b==k==0 and a<=2:
                pairs.append((r,s,2))
    a,b,c = np.array(pairs).T
    return a,b,c


def measures(x,mode):
    z,s = T.robust(x)
    a,b,c = geometry(mode)
    diff = z[:,a]-z[:,b]
    groups = [diff[:,c==i] for i in range(3)]
    scales = np.concatenate([T.amplitude(g) for g in groups],1)
    return z,s,groups,scales


def expand(x,mode,arm):
    z,s,blocks,w = measures(x,mode)
    if arm=="Plain":
        return z,s
    if arm=="Differences":
        return np.column_stack([z,*blocks]),s
    normalized = [u/(w[:,i:i+1]+.16) for i,u in enumerate(blocks)]
    t = np.log(w+.008)
    u = s*(.42+.58*np.sqrt(w[:,0:1]))
    if arm=="Balance":
        return np.column_stack([z,*normalized,t]),u
    if arm=="OnlyTemporal":
        return np.column_stack([z,normalized[0],t]),u
    if arm=="OnlySpatial":
        return np.column_stack([z,*normalized[1:],t]),u
    if arm=="NoTemporal":
        return np.column_stack([z,*normalized[1:]]),s
    raise ValueError(arm)


def matrix(x,mode,arm):
    a,t = expand(x.astype("f4",copy=False),mode,arm)
    return np.ascontiguousarray(a,dtype="f4"),np.ascontiguousarray(t,dtype="f4")


def design(v,mode,arm,seed):
    rng = np.random.default_rng(seed+72124)
    x,y = read(v,indices(4096,len(v),rng),mode)
    a,t = matrix(x,mode,arm)
    return N.statistics(a)


def score(x,y,mode,arm,net,mu,s):
    a,t = matrix(x,mode,arm)
    yhat = net.predict((a-mu)/s)[0]*t
    return float(B.status(y,yhat)["gain"]),yhat


def train(v,dev,mode,arm,seed,steps=4096,cap=None,n=128,depth=3,b=128,rate=.002,
          fixed=2048):
    # Shared draw order across readers. Charge all query-independent
    # statistics and validations to the single-thread process budget.
    tic = time.process_time()
    f,s = design(v,mode,arm,seed)
    net = N.Signal([len(f)]+[n]*depth+[16],np.random.default_rng(seed))
    rng = np.random.default_rng(seed+3105997)
    logs = []
    best = -np.inf
    weights = None
    step_params = None
    for step in range(1,steps+1):
        x,y = read(v,indices(b,len(v),rng),mode)
        a,t = matrix(x,mode,arm)
        p,ctx = net.predict((a-f)/s)
        loss,g = N.loss_and_grad(np.clip(y/t,-3.,3.),p)
        if cap is None:
            phase = max(0.,(step-fixed)/max(1,steps-fixed))
        else:
            phase = 0. if step<=fixed else max(0.,(elapsed-stop)/(cap-stop))
        lr = rate*(.08+.92*.5*(1.+np.cos(np.pi*phase)))
        net.update(ctx,g,lr)
        if not step%128 or step==steps:
            now,_ = score(*dev,mode,arm,net,f,s)
            elapsed = time.process_time()-tic
            logs.append((step,elapsed,now))
            if cap is not None and elapsed>cap:
                break
            if not np.isfinite(now):
                raise FloatingPointError((arm,step))
            if now>best:
                weights = [p.copy()for p in net.params]
                best = now
            if step==fixed:
                step_params = [p.copy()for p in net.params]
                stop = elapsed
    if weights is None or step_params is None:
        raise RuntimeError(("cap",logs[-1]))
    net.params = weights
    return net,step_params,f,s,np.array(logs)


def pilot(path,mode,cap,seed,arms):
    tic = time.process_time()
    dev = samples(path,"dev")
    z = read(dev,indices(4*len(dev),len(dev),None,False),mode)
    v = samples(path,"fit")
    print("sim",mode,len(v),len(z[0]),time.process_time()-tic,flush=True)
    for arm in arms:
        m,p,f,s,trace = train(v,z,mode,arm,seed,steps=102400,cap=cap)
        a = score(*z,mode,arm,m,f,s)[0]
        m.params = p
        c = score(*z,mode,arm,m,f,s)[0]
        print(mode,arm,seed,round(c,3),round(a,3),int(trace[-2,0]),round(trace[-1,1],3),flush=True)


if __name__=="__main__":
    pilot(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),sys.argv[5:])
