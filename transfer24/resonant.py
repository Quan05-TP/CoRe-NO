"""Draw the linear damped prior without any archive input.

One training group contains 16 environments, each with eight different
excitations. Sample speed, damping, support and widths continuously.
Use offsets before, at and after the training prior's time origin to
generate issue-independent exterior and response labels.
"""
import sys,time
from pathlib import Path
import numpy as np
from . import resonance as R, varying as V

BASE = 7839412


def draw(index,groups=16,repeats=8):
    rng = np.random.default_rng(BASE+7739*index)
    pixels = R.pixel()
    _,p,q = R.spectrum()
    at = pixels@p
    v = []
    law = []
    for j in range(groups):
        pos,active = R.stimuli(7203711+index*49157+j,repeats)
        s = rng.uniform(94.,562.)
        k = rng.uniform(0.,65.)
        field = R.initial(pos,active)
        spectral = q@field@q.T
        motion = R.oscillator(s,k,np.arange(15,30))
        response = at@(motion[None]*spectral[:,None])@at.T
        v.append(V.extraction(response))
        law.append((s,k))
    return np.concatenate(v),np.array(law)


def simulate(root,first=0,count=128):
    root.mkdir(parents=True,exist_ok=True)
    tic = time.perf_counter()
    for i in range(first,first+count):
        f = root/f"draw{i:05d}.npz"
        if f.exists():
            raise FileExistsError(f)
        z,p = draw(i)
        if z.shape!=(128,640) or not np.isfinite(z).all():
            raise FloatingPointError(i)
        np.savez(f,x=z,index=i,law=p)
        if i%8==0 or i==first+count-1:
            print(i,round(time.perf_counter()-tic,2),round(float(z.std()),5),flush=True)


if __name__=="__main__":
    simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
