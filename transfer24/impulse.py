"""Local buoyancy impulses in a surrogate fluid, with a hidden control.

Each block has one initial state. At lag 3 or 7 apply an *exterior*
signed impulse with two spatial length scales. A third pair receives
an unresolved interior impulse at issue time, with an exactly identical
measured exterior history. Each of six trials has its own query and
never sees another member's observations.
"""
from pathlib import Path
import numpy as np
import json,time,sys
from hashlib import sha256
from scipy.fft import rfft2
from . import plates as P, volume as V, shifts as S
from . import varying
BASE = 463023181
GROUPS = 128
NAMES = ("Broad","Narrow","Hidden")
SHIFTS = (-7,-3)


def bump(nx,nz,rng):
    # Exact compact support in 20-cell physical coordinates. Apply
    # the odd-extension transform after building the source at nodes.
    i = rng.uniform(8.1,11.9)
    j = rng.uniform(3.65,4.05)
    if rng.random()<.5:
        j = 20.-j
    x = (np.arange(nx)+.5)*20./nx
    z = np.arange(nz//2+1)*40./nz
    def make(center,w,h):
        a = ((x[:,None]-i)/w)**2+((z[None]-center)/h)**2
        y = np.maximum(1.-a,0.)**2
        den = np.sqrt((y*y).sum())
        if den==0.:
            raise ValueError("unresolved input")
        # Equal integrated quadratic energy across grids and widths.
        amp = .09*np.sqrt(nx*nz/800.)
        return (y*amp/den).astype("f4")
    raw = np.array([make(j,2.35,.91),make(j,.98,.81),make(10.,1.35,1.25)])
    outside = (z<5.)|(z>15.)
    if np.any(raw[:2,:,(z>=5.)&(z<=15.)]) or np.any(raw[2,:,outside]):
        raise ValueError("intervention support")
    odd = np.concatenate([raw,-raw[:,:,1:-1][:,:,::-1]],2)
    return rfft2(odd),raw,np.array([i,j])


def trial(index,override=None):
    if index not in range(GROUPS):
        raise ValueError(index)
    seed = BASE+index*129073
    nx,nz,sub = override or ((96,64,27) if index%2==0 else (120,80,34))
    lag = SHIFTS[(index//2)%len(SHIFTS)]
    start = (17,28,42,59)[(index//4)%4]
    rng = np.random.default_rng(seed+97831)
    sim = V.Volume(seed,1,nx,nz,sub)
    impulse,raw,where = bump(nx,nz,rng)
    movie = np.zeros((6,15,20,20),"f4")
    for j in range(0,start+3):
        if j:
            for _ in range(sub):
                sim.step()
        off = j-start
        if off < -12:
            continue
        if off==lag:
            sim.state = np.repeat(sim.state,6,axis=0)
            sim.diss = np.repeat(sim.diss,6,axis=0)
            for k in range(2):
                sim.state[k*2,1] -= impulse[k]
                sim.state[k*2+1,1] += impulse[k]
        if off==0:
            # Apply after the pressure projection and before making
            # the scalar measurement. The unmodified exterior of this
            # localized perturbation is represented exactly in the
            # physical domain, avoiding round-off channels from FFTs.
            pre = sim.frame()
            sim.state[4,1] -= impulse[2]
            sim.state[5,1] += impulse[2]
            u = sim.frame()
            act = sim.wx@(.5*(raw[2,:,:-1]+raw[2,:,1:]))@sim.wz.T
            pre[4] -= act
            pre[5] += act
            if not np.allclose(pre,u,atol=1.e-6,rtol=1.e-6):
                raise ArithmeticError("inconsistent perturbation")
            state = pre
        else:
            state = sim.frame()
        movie[:,off+12] = state
    z = varying.extraction(movie)
    if (not np.array_equal(z[4,:124],z[5,:124]) or
            np.array_equal(z[4,124:140],z[5,124:140])):
        raise ArithmeticError("identical exterior property")
    if not np.isfinite(z).all() or sim.no_slip()>1.e-5:
        raise ArithmeticError("flow")
    return dict(seed=seed,grid=np.array([nx,nz,sub]),lag=lag,cut=start,location=where,
                frames=movie,examples=z,time=sim.dt*sub,coeff=sim.law[0])


def generate(root,offset,stride,stop=GROUPS):
    base = root/"impulses"
    base.mkdir(exist_ok=True,parents=True)
    for j in range(offset,stop,stride):
        p = base/f"b{j:04d}.npz"
        if not p.exists():
            t = time.process_time()
            results = trial(j)
            tmp = p.with_suffix(".part.npz")
            np.savez(tmp,**results,cpu=time.process_time()-t)
            tmp.replace(p)
        with np.load(p,allow_pickle=False)as a:
            if (int(a["seed"])!=BASE+j*129073 or not np.array_equal(a["examples"],
                varying.extraction(a["frames"])) or a["examples"].shape!=(6,640)):
                raise ValueError(p)
            print(j,round(float(a["cpu"]),2),sha256(p.read_bytes()).hexdigest()[:10],flush=True)


if __name__=="__main__":
    generate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
