"""Fixed-update and fixed-process-budget controls on the heat simulator."""
from pathlib import Path
from hashlib import sha256
import sys,time,json
import numpy as np
from . import characteristics as G
B,C,T,S,N,I = G.B,G.C,G.T,G.S,G.N,G.I

ARMS = ("Independent","Standing","Incoming","Outgoing","Symmetric","Scrambled","Backward")
SEEDS = tuple(987821+16573*i for i in range(8))
FIXED = 6144
TIME = 136.
LIMIT = 272.
MAX = 32768
BS = 96
WIDTH = G.WIDTH
DEPTH = 3


def schedule(i,fixed):
    period = 1.5*fixed
    x = min(i/period,1.)
    return .002*(.11+.89*.5*(1.+np.cos(np.pi*x)))


def train(d,dev,mode,arm,seed,fixed=FIXED,budget=TIME,limit=LIMIT,upper=MAX):
    start = time.process_time()
    rng = np.random.default_rng(seed+81275)
    x,_ = S.read(d,S.indices(4096,len(d),rng),mode)
    u,_,_ = I.design(x,I.mixture(mode,rng,len(x),"Recover"),mode)
    mu,sd = N.statistics(u)
    sd = sd.clip(.3)
    net = N.Signal([len(mu)]+[WIDTH]*DEPTH+[G.SIZE],np.random.default_rng(seed))
    model = net,mode,arm,mu,sd
    logs = []
    best = [np.inf,np.inf]
    steps = [None,None]
    weights = [None,None]
    for i in range(1,upper+1):
        x,_,z = S.read(d,S.indices(BS,len(d),rng),mode,True)
        obs,s,_ = I.design(x,I.mixture(mode,rng,len(x),"Drop"),mode)
        y = (z.reshape(BS,160)/s).clip(-3.,3.)
        a,t = net.predict((obs-mu)/sd)
        p,back = G.link(a,arm)
        cost,g = N.loss_and_grad(y,p)
        loss,w = N.loss_and_grad(y[:,C],p[:,C])
        g *= .32
        g[:,C] += w
        net.update(t,back(g),schedule(i,fixed))
        if not i%256 or i==fixed or i==upper:
            h = G.forward(model,dev[0])
            r = float(B.rms(h[:,C]-dev[1]).mean())
            if not np.isfinite(r+loss+cost):
                raise FloatingPointError("dev")
            # Save to memory before taking the timestamp. Include the
            # cost of every dev evaluation and copying the snapshot.
            ckpt = [v.copy()for v in net.params]
            cpu = time.process_time()-start
            for k,yes in enumerate((i<=fixed,cpu<=budget)):
                if yes and r<best[k]:
                    best[k],steps[k],weights[k] = r,i,ckpt
            logs.append([i,r,cpu])
            if cpu>limit:
                raise TimeoutError((mode,arm,i,cpu))
            if i>=fixed and cpu>=budget:
                break
    if not all(steps) or i<fixed or cpu<budget:
        raise ValueError("incomplete")
    return (mode,arm,seed,mu,sd),steps,logs,weights


def location(root,mode,index,arm):
    if arm not in ARMS or mode not in B.MODES or index not in range(8):
        raise ValueError("fit identity")
    return root/"propagate"/mode/f"s{index}"/(arm+".npz")


def save(out,bundle):
    setup,steps,logs,w = bundle
    mode,arm,seed,mu,sd = setup
    tmp = out.with_suffix(".part.npz")
    vals = {f"p{j}_{i}":v for j,t in enumerate(w)for i,v in enumerate(t)}
    np.savez(tmp,mode=mode,arm=arm,seed=seed,mu=mu,sd=sd,steps=steps,logs=logs,**vals)
    tmp.replace(out)


def load(out,mode,arm,seed,which,fixed=FIXED,budget=TIME,limit=LIMIT):
    j = ("step","timed").index(which)
    with np.load(out,allow_pickle=False)as h:
        if str(h["mode"])!=mode or str(h["arm"])!=arm or int(h["seed"])!=seed:
            raise ValueError("metadata")
        a = h["logs"]
        keep = a[:,0]<=fixed if not j else a[:,2]<=budget
        vals = a[keep]
        if (not len(vals) or h["steps"][j]!=vals[vals[:,1].argmin(),0] or
                fixed not in a[:,0] or np.any(np.diff(a[:,2])<0) or a[-1,2]<budget
                or a[-1,2]>limit or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0)):
            raise ValueError("invalid budget")
        mu,sd = h["mu"],h["sd"]
        net = N.Signal([len(mu)]+[WIDTH]*DEPTH+[G.SIZE],np.random.default_rng(seed))
        q = [h[f"p{j}_{i}"]for i in range(net.n)]
        if any(b.shape!=p.shape or not np.isfinite(b).all() for p,b in zip(net.params,q)):
            raise ValueError("bad weights")
        net.params = q
        price = [int(h["steps"][j]),int(vals[-1,0]),float(vals[-1,2]),float(a[-1,2])]
    return (net,mode,arm,mu,sd),price


def order(index):
    # Different orders under the same random initialization.
    return [ARMS[(3*index+j)%len(ARMS)]for j in range(len(ARMS))]


def series(root,mode,indices):
    d = I.materialize(root/"training",256)
    dev = I.sample(root/"training","dev",mode)
    if d.shape!=(2432,100,20,20) or dev[0].shape!=(896,75):
        raise ValueError("library")
    for i in indices:
        seed = SEEDS[i]
        for arm in order(i):
            out = location(root,mode,i,arm)
            out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():
                save(out,train(d,dev,mode,arm,seed))
            _,p = load(out,mode,arm,seed,"step")
            _,q = load(out,mode,arm,seed,"timed")
            print(mode,i,arm,p[0],q[0],q[1],round(p[2],2),round(q[2],2),round(q[3],2),
                  sha256(out.read_bytes()).hexdigest()[:12],flush=True)


if __name__=="__main__":
    series(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:])))
