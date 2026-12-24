"""Generate fresh trains of translated, paired impulse responses.

Independent from the 128-block intervention trial. Do not import
its outcomes. Each sign sees identical coefficients and initial
conditions. The signed impulse is the only difference. One central
and two neighboring locations can be used as distinct training views,
and inference on any such view gets only one sign and one location.
"""
from pathlib import Path
import sys,json,time
from hashlib import sha256
import numpy as np
from . import impulse as I
V = I.V
BASE = 583292341
SPLITS = {"fit":(0,1536),"dev":(1536,1728),"check":(1728,1920),
          "reserve":(1920,2176)}
GRIDS = [(64,40,18),(80,48,22),(96,64,28),(120,80,34)]
FRAMES = 23
INJECT = 12
CUTS = (14,15,16,17,18,19,20)


def config(j):
    if not 0<=j<SPLITS["reserve"][1]:
        raise ValueError(j)
    seed = BASE+139933*j
    if j<SPLITS["reserve"][0]:
        grid = 0 if j%8<4 else (1 if j%8<7 else 2)
        origin = np.random.default_rng(seed+77518).integers(13,59)
    else:
        # Same intervention family, held-out warm-up times and grids.
        grid = 2+(j%2)
        origin = (16,24,38,52)[(j//2)%4]
    return seed,GRIDS[grid],origin


def trial(j):
    seed,(nx,nz,sub),when = config(j)
    rng = np.random.default_rng(seed+391779)
    sim = V.Volume(seed,1,nx,nz,sub)
    impulse,raw,where = I.bump(nx,nz,rng)
    # The broad and narrow pulse share center and incident energy.
    # Preserve equality of forcing power under the coarser quadrature.
    movie = np.empty((4,FRAMES,20,20),"f4")
    for s in range(when+FRAMES-INJECT):
        if s:
            for _ in range(sub):
                sim.step()
        i = s-when+INJECT
        if i<0:
            continue
        if i==INJECT:
            sim.state = np.repeat(sim.state,4,axis=0)
            sim.diss = np.repeat(sim.diss,4,axis=0)
            for k in range(2):
                sim.state[k*2,1] -= impulse[k]
                sim.state[k*2+1,1] += impulse[k]
        movie[:,i] = sim.frame()
    if not np.isfinite(movie).all() or np.abs(movie).max()>3. or sim.no_slip()>1.e-5:
        raise ArithmeticError("inconsistent simulation")
    return dict(seed=seed,frame=movie,when=when,position=where,
                grid=np.array([nx,nz,sub]),thermo=sim.law[0],clock=sim.dt*sub)


def location(root,j):
    return root/"intervene"/f"{j:05d}.npz"


def open_one(root,j):
    file = location(root,j)
    seed,d,m = config(j)
    with np.load(file,allow_pickle=False)as h:
        v = h["frame"]
        if (int(h["seed"])!=seed or int(h["when"])!=int(m) or tuple(h["grid"])!=d or
                v.shape!=(4,FRAMES,20,20) or not np.isfinite(v).all()):
            raise ValueError("identity")
        if (np.any(v[:,:INJECT]!=v[0,:INJECT]) or np.all(v[0,INJECT]==v[1,INJECT]) or
                np.all(v[2,INJECT]==v[3,INJECT])):
            raise ValueError("sign")
        return v,float(h["cpu"])


def generate(root,start,stride,stop):
    if stride<=0 or start<0 or stop>SPLITS["reserve"][1]:
        raise ValueError((start,stride,stop))
    d = root/"intervene"
    d.mkdir(exist_ok=True,parents=True)
    total = 0.
    now = time.perf_counter()
    for k,j in enumerate(range(start,stop,stride)):
        f = location(root,j)
        if not f.exists():
            t = time.process_time()
            h = trial(j)
            tmp = f.with_suffix(".part.npz")
            np.savez(tmp,**h,cpu=time.process_time()-t)
            tmp.replace(f)
        _,cpu = open_one(root,j)
        total += cpu
        if k%8==0 or j+stride>=stop:
            print("block",start,stride,j,k+1,round(cpu,3),round(total,2),
                  round(time.perf_counter()-now,1),flush=True)


def receipt(root,fold):
    entries = []
    for j in range(*SPLITS[fold]):
        f = location(root,j)
        x,cost = open_one(root,j)
        entries.append([f.name,sha256(f.read_bytes()).hexdigest(),cost,
                        sha256(x[0,:INJECT].tobytes()).hexdigest()])
    if len({k[3]for k in entries})!=len(entries):
        raise ValueError("duplicate history")
    f = root/"intervene"/(fold+".json")
    if f.exists() and json.loads(f.read_bytes())!=entries:
        raise ValueError("records changed")
    f.write_bytes((json.dumps(entries,indent=1)+"\n").encode())
    print(fold,len(entries),sha256(f.read_bytes()).hexdigest(),sum(k[2]for k in entries))
    return entries


if __name__=="__main__":
    if sys.argv[2]=="receipt":
        ids = [k[3] for s in SPLITS for k in receipt(Path(sys.argv[1]),s)]
        if len(ids)!=len(set(ids)):
            raise ValueError("duplicate history")
    else:
        generate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
