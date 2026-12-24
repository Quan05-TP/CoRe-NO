"""A shared library of fitted variable-medium propagation paths.

The only query argument is a 75-entry measured trace. Simulation indices
are used by the offline loader, never by the inverse procedure. All calls
are independent across samples. Each path retains its own outer residual
and all consecutive increments on the four by ten center strip.
"""
import json,sys,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from . import sets as S, hypotheses as H, inverse as I, pulse as P
from . import advection as A
B = S.B
N = 40
STEPS = 46
WIDTH = 6
SEED = 19372119
BATCH = 32
KIND = ("stripes","lens")


def responses(source,speed,layer,mode):
    n = len(source)
    cut = 18 if layer else 13
    m = int(np.ceil(n/20*(1.03 if layer else 1.65)/.52))
    u,q = P.march(source,speed,m,cut,I.plan(mode),True)
    # t=0 sits at index 1. Use the five states at offsets -2 to +2.
    c = n//20
    z = q[1+(cut+np.arange(-2,3))*m,8*c:12*c,5*c:15*c]
    r = np.diff(z.reshape(5,4,c,10,c).mean(axis=(2,4)),axis=0).reshape(-1)
    if not np.allclose(u[75:],r[A.CORE],atol=2.e-11,rtol=1.e-9):
        raise ArithmeticError("readout mismatch")
    return u[:75],r


def solve(x,mode,pr):
    if x.shape!=(len(x),75) or pr.shape!=(len(x),2) or mode not in B.MODES:
        raise ValueError("masked inversion")
    raw = x.astype("f8")
    record = H.candidates(raw,mode,pr,budget=WIDTH,steps=STEPS,n=N,keep_paths=True)
    profile = record["fit"]
    traces = np.zeros((len(raw),WIDTH,75))
    rays = np.zeros((len(raw),WIDTH,160))
    for a,r in enumerate(profile):
        for j,row in enumerate(r):
            layer = row[0]==0
            u,c,_ = I.latent(record["latent"][a][j],row[2],layer,int(row[6]),N)
            t,d = responses(u,c,layer,mode)
            err = np.sum((t-raw[a])**2)/(np.sum(raw[a]*raw[a])+1.e-10)
            if not np.allclose(row[8:],d[A.CORE]) or abs(row[3]-err)>1.e-7:
                raise ArithmeticError("inconsistent replay")
            traces[a,j] = t
            rays[a,j] = d
    del record["latent"]
    return dict(**record,traces=traces.astype("f4"),rays=rays.astype("f4"))


def fit_priors(root,mode):
    return {k:B.select(S.new(root/"training",k),mode) for k in KIND}


def order(fold,n):
    rng = np.random.default_rng(SEED+list(S.SLICES).index(fold))
    return np.column_stack([i*n+rng.permutation(n) for i in range(2)]).ravel()


def sample(root,mode,fold,limit):
    if fold not in S.SLICES:
        raise ValueError(fold)
    rows = [S.new(root/"training",key,fold) for key in KIND]
    ids = order(fold,len(rows[0]))[:limit]
    p = np.concatenate(rows)[ids]
    if len(p)!=limit:
        raise ValueError(limit)
    x = p[:,B.geometry(mode)[1]]
    z = p[:,140:].reshape(-1,5,10,10)[:,-4:,3:7].reshape(-1,160)
    if not np.array_equal(p[:,124:140],z[:,A.CORE]):
        raise ArithmeticError("label alignment")
    return x,z,ids


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read(where,x):
    packets = []
    for j in range(0,len(x),BATCH):
        f = where/f"{j:06d}.npz"
        with np.load(f,allow_pickle=False) as z:
            if (int(z["batch"])!=j or str(z["input"])!=digest(x[j:j+BATCH])
                    or int(z["steps"])!=STEPS or int(z["resolution"])!=N):
                raise ValueError(f)
            packets.append({k:z[k] for k in z.files if z[k].ndim>0})
    return {k:np.concatenate([p[k] for p in packets]) for k in packets[0]}


def create(home,mode,fold,limit,start=0,stride=1):
    if limit%BATCH or start>=stride:
        raise ValueError((limit,start,stride))
    where = home/"paths"/mode/fold
    where.mkdir(exist_ok=True,parents=True)
    t = time.perf_counter()
    x,_,_ = sample(home,mode,fold,limit)
    prior = H.prior(x,fit_priors(home,mode))
    for j in range(start*BATCH,limit,stride*BATCH):
        f = where/f"{j:06d}.npz"
        p = slice(j,j+BATCH)
        if f.exists():
            with np.load(f,allow_pickle=False) as z:
                if str(z["input"])!=digest(x[p]) or int(z["batch"])!=j:
                    raise ValueError(f)
            continue
        t0 = time.process_time()
        z = solve(x[p],mode,prior[p])
        cost = time.process_time()-t0
        temp = f.with_suffix(".part.npz")
        np.savez(temp,**z,input=digest(x[p]),batch=j,cpu=cost,resolution=N,steps=STEPS)
        temp.replace(f)
        print(mode,fold,j+BATCH,round(cost,3),round(time.perf_counter()-t,2),flush=True)


if __name__=="__main__":
    root = Path(sys.argv[1])
    mode = sys.argv[2]
    for job in sys.argv[3:]:
        name,count = job.split("=")
        create(root,mode,name,int(count))
