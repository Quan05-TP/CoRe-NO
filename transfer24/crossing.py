"""Crossed intervention simulation with randomized background and resolution.

Generate two grids using a common random seed. Their continuous law
and treatment coordinates are paired, their fields need not coincide.
A paired seed is the sole resampling unit, even across grids.
"""
from pathlib import Path
import numpy as np
from hashlib import sha256
import sys,time,json
from . import intervene as D
I,V = D.I,D.V
COUNTS = {"learn":384,"screen":128,"test":512}
OFFSETS = {"learn":0,"screen":384,"test":512}
BASE = 9853280141
GRIDS = ((96,64,28),(120,80,34))
WINDOWS = (3,7)
NAME = "age"


def config(fold,i):
    if not 0<=i<COUNTS[fold]:
        raise ValueError("block")
    j = i+OFFSETS[fold]
    # One of four background types and four ages of the pre-pulse state.
    # Give background its own cyclic index, orthogonal to both time and mesh.
    h = (j//4)%4
    seed = BASE+149339*j
    seed += (h-seed)%4
    return seed,(16,24,38,52)[j%4],h


def check():
    first = [D.config(j)[0]for j in range(D.SPLITS["reserve"][1])]
    keys = first+[config(fold,i)[0]for fold in COUNTS for i in range(COUNTS[fold])]
    if len(set(keys))!=len(keys):
        raise ValueError("seed")
    for fold,n in COUNTS.items():
        cells = np.zeros((4,4),int)
        for j in range(n):
            s,t,h = config(fold,j)
            if (s%4)!=h:
                raise ValueError("background")
            cells[h,j%4] += 1
        if not np.all(cells==n//16):
            raise ValueError("crossing")


def trial(fold,i):
    seed,start,h = config(fold,i)
    draws,pre,locations,law,dt = [],[],[],[],[]
    for nx,nz,sub in GRIDS:
        sim = V.Volume(seed,1,nx,nz,sub)
        pulses,raw,where = I.bump(nx,nz,np.random.default_rng(seed+391779))
        frame = np.empty((4,D.FRAMES,20,20),"f4")
        for t in range(start+D.FRAMES-D.INJECT):
            if t:
                for _ in range(sub):
                    sim.step()
            f = t-start+D.INJECT
            if f<0:
                continue
            if f==D.INJECT:
                sim.state = np.repeat(sim.state,4,axis=0)
                sim.diss = np.repeat(sim.diss,4,axis=0)
                for k in range(2):
                    sim.state[2*k,1] -= pulses[k]
                    sim.state[2*k+1,1] += pulses[k]
            frame[:,f] = sim.frame()
        if (not np.isfinite(frame).all() or np.abs(frame).max()>3. or
                sim.no_slip()>1.e-5 or np.any(frame[:,:D.INJECT]!=frame[:1,:D.INJECT])):
            raise ArithmeticError("physical check")
        pre.append(sha256(frame[0,:D.INJECT].tobytes()).hexdigest())
        draws.append(frame)
        law.append(sim.law[0])
        dt.append(sim.dt*sub)
        locations.append(where)
    if (not np.array_equal(*locations)or not np.allclose(*law)or not np.isclose(*dt)):
        raise ArithmeticError("mismatched conditions")
    return dict(seed=seed,frame=np.stack(draws),pre=np.array(pre),
                position=locations[0],law=law[0],delta=dt[0],start=start,type=h)


def location(root,fold,i):
    return root/NAME/fold/f"block{i:04d}.npz"


def validate(root,fold,i):
    f = location(root,fold,i)
    with np.load(f,allow_pickle=False)as z:
        if (int(z["seed"]),int(z["start"]),int(z["type"]))!=config(fold,i):
            raise ValueError("identity")
        return [f.name,sha256(f.read_bytes()).hexdigest(),float(z["cpu"]),z["pre"].tolist()]


def generate(root,jobs,offset):
    check()
    if not 0<=offset<jobs:
        raise ValueError("stride")
    for fold,n in COUNTS.items():
        d = root/NAME/fold
        d.mkdir(exist_ok=True,parents=True)
        for a,i in enumerate(range(offset,n,jobs)):
            f = location(root,fold,i)
            if not f.exists():
                t = time.process_time()
                v = trial(fold,i)
                part = f.with_suffix(".part.npz")
                np.savez(part,**v,cpu=time.process_time()-t)
                part.replace(f)
            _,digest,elapsed,_ = validate(root,fold,i)
            if a%4==0 or i+jobs>=n:
                print(offset,fold,i,round(elapsed,3),digest[:10],flush=True)


def receipts(root,folds):
    check()
    history = [k[3]for tag in D.SPLITS for k in json.loads(
                         (root/"intervene"/(tag+".json")).read_bytes())]
    for fold in folds:
        rows = [validate(root,fold,j)for j in range(COUNTS[fold])]
        history.extend(h for k in rows for h in k[3])
        if len(set(history))!=len(history):
            raise ValueError("duplicated")
        f = root/NAME/(fold+".json")
        if f.exists()and json.loads(f.read_bytes())!=rows:
            raise ValueError("state changed")
        f.write_bytes((json.dumps(rows,indent=1)+"\n").encode())
        print(fold,len(rows),sha256(f.read_bytes()).hexdigest(),
              sum(k[2]for k in rows),flush=True)


if __name__=="__main__":
    root = Path(sys.argv[1])
    if sys.argv[2]=="verify":
        receipts(root,sys.argv[3:]or COUNTS)
    else:
        generate(root,*map(int,sys.argv[2:]))
