"""Heterogeneous wave prior. No public trajectories are imported."""
from pathlib import Path
import sys,time,json
import numpy as np
from observatory.h22 import bank as B

BANDS = (60,80,100,120)
COUNTS = (2,3,4,5,6)


def sources(rng,n,layer):
    # Standard deviations measured in units of the 20-cell grid.
    # Mild spacing prior for layered media only.
    count = rng.choice(COUNTS[:-1] if layer else COUNTS)
    values = []
    margin = (.086 if layer else 1/6)
    for _ in range(count):
        for attempt in range(60):
            w = rng.uniform(.74,1.48) if layer else rng.uniform(.55,1.5)
            a,b = rng.uniform(margin,1-margin,2)*20
            if not layer or all(np.hypot(a-i,b-j)>2.5*.5*(w+s) for i,j,s in values):
                break
        values.append((a,b,w))
    return np.asarray(values)


def stimulus(t,q):
    a,b,w = q.T
    mat = lambda p:np.exp(-.5*((t[:,None]-p)/w)**2)
    return mat(a)@mat(b).T


def layers(t,rng):
    n = rng.integers(3,7)
    c = rng.uniform(.409,.854,n)
    h = np.arange(1,11)
    w = rng.random((10,n-1))/h[:,None]
    v = np.sin((np.pi/10)*t[:,None]*h)@w
    v /= np.abs(v).max(0).clip(1.e-8)
    # Correlated frontiers with non-intersection by construction.
    jumps = (np.arange(1,n)+rng.uniform(-.18,.18,(n-1,))+.28*v)*(20./n)
    return c[(t[:,None,None]>=jumps).sum(2)]


def gauss(t,rng):
    c = rng.uniform(.48,.808)
    v = np.full((len(t),len(t)),c)
    for a,b in ((5.,5.),(5.,15.),(15.,5.),(15.,15.)):
        i,j = rng.uniform(-6.25,6.25,2)
        s = rng.uniform(20/12.,20/6.)
        w = rng.uniform(.276,.68)
        d = (t[:,None]-a-i)**2+(t[None,:]-b-j)**2
        v += w*np.exp(-.5*d/(s*s))
    return v


def problem(seed,layer,n):
    rng = np.random.default_rng(seed)
    t = (np.arange(n)+.5)*(20./n)
    params = sources(rng,n,layer)
    u = stimulus(t,params)
    if layer:
        u /= u.max()
    c = layers(t,rng) if layer else gauss(t,rng)
    return u,c,18 if layer else 13


def extraction(f):
    g = json.loads(Path(B.__file__).with_name("geometry.json").read_bytes())
    i,j,t = np.array(g["grid"]).T
    d = np.diff(f[:,-7:,5:15,5:15],axis=1)[:,[0,2,3,4,5]].reshape(len(f),-1)
    return np.column_stack([f[:,f.shape[1]-3+t,i,j],d[:,B.CENTER],d]).astype("<f4")


def draw(start,b,n,layer):
    from observatory.h22.crosswave import pressure
    a = []
    for i in range(start,start+b):
        u,c,cut = problem(13774703+i+2000000*int(layer),layer,n)
        a.append(pressure(u,c,cut))
    return np.stack(a)


def prepare(root,layer,start,count,n=80,b=128,transpose=False):
    root = root/("stripes" if layer else "lens")
    root.mkdir(parents=True,exist_ok=True)
    tic = time.perf_counter()
    for idx in range(start,start+count):
        path = root/f"draw{idx:05d}.npz"
        if path.exists():
            raise FileExistsError(path)
        a = draw(idx*b,b,n,layer)
        v = extraction(a)
        if not np.isfinite(v).all():
            raise ValueError("unstable")
        record = dict(x=v,index=idx,n=n)
        if transpose:
            record.update(transpose=extraction(a.swapaxes(-2,-1)))
        np.savez(path,**record)
        if not (idx-start)%10:
            print(root.name,idx,n,b,round(time.perf_counter()-tic,2),round(float(a.std()),4),flush=True)


if __name__=="__main__":
    prepare(Path(sys.argv[1]),*map(int,sys.argv[2:]))
