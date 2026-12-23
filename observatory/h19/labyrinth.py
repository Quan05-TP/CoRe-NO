"""Reuse the H18 TVD sweeps on independent room layouts with shorter histories."""
import sys,math,time
import numpy as np
from pathlib import Path
import torch
from ..h15 import riemann
from ..h17 import cavity
from ..h18.chambers import config,geometry
from . import pairs as sequence
BASE=19251000
NSTEPS=32
BATCH=384

def run(n,bs,seed,cut,delta,check=False,thick=False):
    import cupy as cp
    p,rho,kind=geometry(n,bs,seed,thick=thick)
    z=2*rho.sqrt()
    q,u,v,w,o=[torch.zeros_like(p)for _ in range(5)]
    tensors=(p,q,z,u,v,w,o)
    data={x.data_ptr():cp.from_dlpack(x)for x in tensors}
    kernels=[cp.RawKernel(prefix+riemann._SWEEP,"sweep")for prefix in ("#define REFLECT_X 1\n","")]
    stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream or 0)
    nsub=math.ceil(n*delta*math.sqrt(math.e)/.83)
    dt=n*delta/(2*nsub)
    count=(bs-bs//2)*n*n
    size=p.numel()
    def step(x,y,s,r,dim):
        keys=tuple(data[a.data_ptr()].reshape(-1)for a in (x,y,z,s,r))
        for i,(start,end)in enumerate(((0,count),(count,size))):
            args=tuple(a[start:end] for a in keys)
            kernels[i]((((end-start)+255)//256,),(256,),args+(np.int32(n),np.int32(end-start),
                   np.int32(n if dim==1 else 1),np.float32(dt)),stream=stream)
            if check and j<2:
                a=slice(start//(n*n),end//(n*n))
                X,Y=riemann.reference(x[a],y[a],z[a],dim,dt,i==0)
                torch.testing.assert_close(X,s[a],atol=.00008,rtol=.0001)
                torch.testing.assert_close(Y,r[a],atol=.00008,rtol=.0001)


    frames={}
    for j in range((cut+3)*nsub):
        if j%2:
            step(p,w,q,o,2)
            step(q,u,p,v,1)
        else:
            step(p,u,q,v,1)
            step(q,w,p,o,2)
        u,v=v,u
        w,o=o,w
        if (j+1)%nsub==0:
            k=cut-(j+1)//nsub
            if k in sequence.REQUIRED:
                frames[k]=p.view(bs,20,n//20,20,n//20).mean((2,4))
    if not torch.isfinite(p).all()or p.abs().max()>180.:raise ValueError("amplitude")
    speed=4./z
    par=torch.stack((speed.mean((1,2)),speed.std((1,2)),kind.float()),1)
    return sequence.pair(frames),par.repeat_interleave(2,0).cpu().numpy()

def simulate(root,slot,count=NSTEPS,bs=BATCH):
    torch.set_num_threads(1)
    dest=root/"labyrinth"
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for i in range(count):
        f=dest/f"s{slot:02d}.{i:04d}.npz"
        if f.exists():continue
        seed=BASE+8*i+slot
        n,cut,interval=config(slot,i)
        thick=(slot+5*i)%8<6
        d,par=run(n,bs,seed,cut,interval,i<2,thick)
        cavity.save(d,f,params=par,seed=seed,n=n,cadence=interval,cut=cut,thick=thick)
        if i%5==0 or i==count-1:
            print(slot,i,seed,n,round(time.monotonic()-start,2),float(d["y"].std()),flush=True)
    print("LABYRINTH COMPLETE",slot,flush=True)
if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
