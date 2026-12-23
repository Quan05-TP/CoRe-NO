"""Compare fixed and moving forcing and nonuniform timing on paired episodes.

A single simulation produces two origin times. The irregular cadence
is never delivered as an input. It is logged for auditing sampling.
"""
from pathlib import Path
import sys,time
import numpy as np
import torch
from ..h16 import heated
from ..h17 import cavity
from . import pairs

BASE=19423000


def cadence(slot,i,jitter=True,mixed=False):
    # Partition-neutral clock. The first twelve intervals are uniform.
    # Subsequent perturbations are shared by the batch.
    # The stationary branch of the mixed prior is selected with
    # (slot+i//8)%4<2. Reusing this index would skip two grids.
    # Preserve the sessions used by swap.py under their original clock.
    family=slot+i//8
    if mixed:family+=2*((i//16+i//8)%2)
    nx,nz,stride,filt=heated.schedule(family)
    seed=BASE+8*i+slot
    rng=np.random.default_rng(seed)
    j=(.0,.08,.12,.17,.05,.14,.25,.2)[(slot+3*i)%8]if jitter else 0.
    step=stride+((3*i+slot*7)%5)-2
    grid=[max(1,round(step*(1.+(j*rng.uniform(-.95,1.6)if f>=12 else 0.))))
          for f in range(1,30)]
    return nx,nz,stride,filt,grid


def episode(box,grid,step):
    frames={}
    for frame,n in enumerate(grid,1):
        for _ in range(n):step()
        if 26-frame in pairs.REQUIRED:
            frames[26-frame]=box.frame(box.state)
    return pairs.pair(frames)


def check(d,slot,i,regular=False,mixed=False):
    nx,nz,stride,filt,grid=cadence(slot,i,not regular,mixed)
    if (str(d["schema"]),float(d["cadence"]),int(d["n"]),int(d["nx"]))!=(
        "pulse",1./stride,nz,nx) or not np.array_equal(d["schedule"],grid):
        raise ValueError("thermal pulse metadata")
    if not 0<=float(d["wall"])<.0001:raise ValueError("wall")
    if int(d["seed"])!=BASE+8*i+slot:raise ValueError("seed")
    return nz


def simulate(root,slot,count=48,bs=256,key="pulse",regular=False,selected=None):
    torch.set_num_threads(1)
    dest=root/key
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lock=None
        for i in range(count):
            if selected is not None and not selected(slot,i):continue
            file=dest/f"s{slot:02d}.{i:04d}.npz"
            if file.exists():
                with np.load(file)as d:check(d,slot,i,regular,key=="rolls")
                continue
            seed=BASE+8*i+slot
            nx,nz,stride,filt,grid=cadence(slot,i,not regular,key=="rolls")
            raw=heated.Domain(bs,nx,nz,seed,dt=.5/stride,filter_strength=filt)
            def advance():box.state.copy_(box.step(box.step(box.state)))
            if lock!=(nx,nz,stride,filt):
                lock=(nx,nz,stride,filt)
                box=heated.Domain(bs,nx,nz,seed,dt=.5/stride,filter_strength=filt)
                advance()
                advance()
                expected=box.state.clone()
                box.state.zero_()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):advance()
                graph.replay()
                graph.replay()
                torch.testing.assert_close(box.state,expected,rtol=.002,atol=.0001)
            for k in ("drive","S","half","truth"):
                getattr(box,k).copy_(getattr(raw,k))
            box.state.zero_()
            d=episode(box,grid,graph.replay)
            w=box.wall_error()
            if w>=.0001 or not torch.isfinite(box.state).all()or box.frame(box.state).abs().max()>3:
                raise ValueError(("unstable",seed,w))
            p=raw.truth.repeat_interleave(2,0).cpu().numpy()
            if key=="rolls":p=p[:,[0,1,4]]
            cavity.save(d,file,n=nz,nx=nx,seed=seed,wall=w,params=p,half=0,
                         cadence=1./stride,schedule=grid,schema="pulse")
            if i%4==0 or count<=8:print(slot,i,seed,nz,round(time.monotonic()-start,2),flush=True)


def pilot(root):
    for s in (0,4):
        for regular in (False,True):
            simulate(root,s,4,192,"pulse_regular"if regular else "pulse",regular)


if __name__=="__main__":pilot(Path(sys.argv[1]))
