"""A crossed 3-D slab uses two disturbances and two diffusivities.

The clocks and slice locations are shared among all four cells.
Never provide a sibling plane at prediction time.
"""
from pathlib import Path
import math,sys,time
import torch
import numpy as np
from ..h19.plumes import Slab,fft,real
from . import bank as B

def start(seed,n,dt):
    rng=torch.Generator(device="cpu").manual_seed(seed)
    def u():return float(torch.rand((),generator=rng))
    box=Slab(n,2*math.pi,dt,device="cpu")
    log0=np.log10(2500.)
    factor=(1 if u()>.5 else -1)*(.08+.445*u())
    ra=torch.tensor([log0,log0+factor]*2,dtype=torch.float32)
    pr=torch.tensor([.7,.55+.52*u()]*2)
    nu=10.**(-.5*ra)*torch.sqrt(pr)
    box.damp=torch.stack([nu,nu,nu,nu/pr],1)[:,:,None,None,None]*box.lap*box.keep
    noise=torch.randn(2,4,n,n,n,generator=rng)
    radius=10.+59.*u()
    amp=10.**(-1.75+.82*u())
    close=u()<.5
    if close:noise[1]=noise[0]+(.12+.24*u())*noise[1]
    a=box.project(fft(noise)*torch.exp(-box.lap/radius))
    a=a*(amp/real(a).square().mean((1,2,3,4)).sqrt())[:,None,None,None,None]
    box.state=a.repeat_interleave(2,0).contiguous()
    box.plane=torch.randint(n,(1,),generator=rng).expand(4)
    box.offset=torch.randint(n,(1,),generator=rng).expand(4)
    return box,int(close)+2*int(factor>0)

def simulate(seed,n=24,dt=.05,burn=32.,gap=.5):
    box,flag=start(seed,n,dt)
    steps=int(round(burn/dt))
    count=int(round(gap/dt))
    for _ in range(steps):box.step()
    obs=[]
    for k in range(15):
        if k:
            for _ in range(count):box.step()
        obs.append(box.view().reshape(4,8,20,20).transpose(0,1))
    # Four simulated cells for each plane. All stay on one split.
    fields=torch.stack(obs,2).flatten(0,1)
    out=box.residuals()
    if (out["wall"]>.00005 or out["div"]>.0001 or out["peak"]>2.5 or out["count"] or
        not torch.isfinite(fields).all()):raise ValueError((seed,out))
    return fields.numpy(),flag,out

def timing():
    for n,dt in [(20,.05),(24,.05),(28,.04)]:
        tic=time.perf_counter()
        u,f,r=simulate(346601,n,dt,burn=4.,gap=.2)
        cost=(time.perf_counter()-tic)
        a=np.diff(u[:,-2:,8:12,8:12],axis=1).reshape(len(u),-1)
        print(n,"sec",round(cost,3),"rms",round(float(np.median(B.rms(a))),6),
              "max",round(float(np.abs(u).max()),5),"constraints",r,flush=True)

if __name__=="__main__"and sys.argv[1]=="time":
    torch.set_num_threads(1)
    timing()

def config(i):
    n=(20,24,28,24,24,28,24,20)[i%8]
    # 28 needs dt<=.04. Use .5/14 so the standard cadence is exact.
    dt=.5/(14 if n==28 else 10)
    gap=(.5,.5,.5,.4,.5,.6,.5,.5)[(i//8+i)%8]
    return n,dt,26.+((i*71+1)%27),gap

def generate(root,start,count):
    from . import crosswave as C
    tic=time.perf_counter()
    for i in range(start,start+count):
        name="slab"
        path=root/name/f"{i:04d}.npz"
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():raise FileExistsError(path)
        s=35463202+i
        cfg=config(i)
        u,f,r=simulate(s,*cfg)
        x,d=C.project(u)
        np.savez(path,x=x,d=d,seed=8*s+np.arange(8),flag=np.full(8,f),unit=s,cfg=cfg,**r)
        if i%4==3 or i==start or i==start+count-1:
            print("slab",i+1,(i+1-start)*32,round(time.perf_counter()-tic,1),
                  "motion",np.round(np.median(B.rms(x[:,124:])),6),flush=True)

if __name__=="__main__" and sys.argv[1]=="build":
    torch.set_num_threads(1)
    generate(Path(sys.argv[2]),*map(int,sys.argv[3:]))
