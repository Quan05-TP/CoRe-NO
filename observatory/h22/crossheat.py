"""Cross wall drives and dissipation on a common clock. Training only."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from ..h16.heated import Domain
from . import bank as B

def parameters(seed):
    rng=np.random.default_rng(seed)
    def draw():return rng.uniform((.2,.1,.01),(.8,.3,.05))
    p=draw()
    f=int(rng.integers(4))
    if f&1:
        q=p+rng.normal(size=3)*[.025,.015,.003]
        q=q.clip((.125,.075,.004),(.875,.335,.067))
    else:q=draw()
    a=np.log10(2.e6)
    amp=rng.uniform(.028,.255)
    ra=a+amp*rng.choice([-1.,1.])
    pr=10.**rng.uniform(-.115,.115)
    s=(a,1.)
    t=(ra,pr)
    if f&2:
        # Jointly vary viscosity and diffusion keeping Pr fixed.
        t=(ra,1.)
    fields=np.asarray([(*pair,*src)for src in (p,q)for pair in (s,t)])
    return fields,f

def prepare(v,nx,nz,step,filter_strength):
    a=Domain(len(v),nx,nz,1355,device='cpu',dt=step,filter_strength=filter_strength)
    ix=torch.fft.fftfreq(nx,1/nx)[:,None]
    iz=torch.fft.rfftfreq(nz,1/nz)[None,:]
    k=ix*(2.*np.pi/4)
    l=iz*np.pi
    d=k*k+l*l
    cut=(ix.abs()<nx/3)&(iz>0)&(iz<nz/3)
    a.truth=torch.as_tensor(v,dtype=torch.float32)
    lr,pr,center,width,cap=a.truth.T
    kappa=10.**(-lr/2.)*pr.rsqrt()
    diss=torch.stack([pr*kappa,kappa],1)[:,:,None,None]*d
    high=((ix*3/nx)**2+(iz*3/nz)**2)**4
    a.half=torch.exp(-step*.5*(diss+filter_strength*high))*cut
    x=torch.arange(nx)/nx
    a.drive=cap[:,None]*torch.exp(-.5*((x-center[:,None])/width[:,None]).square())
    a.S=(-nz*kappa[:,None,None]*torch.fft.fft(a.drive)[:,:,None])*a.dz
    return a

def clock(seed,regular=False):
    rng=np.random.default_rng(seed)
    if regular:return np.arange(14.,29.)
    # Times from a synthetic jitter model. All four cells see the same clock.
    t=np.arange(14.,29.)+rng.uniform(.72,1.61)
    t+=rng.normal(size=len(t))*.062
    if np.min(np.diff(t))<.5:raise ValueError("spacing")
    return t

CONFIG=((80,48,30,1.18),(96,64,40,1.38),(120,80,48,1.13),(144,80,48,.8))
def episode(seeds,times,cfg,refine=1):
    v,f=zip(*(parameters(s)for s in seeds))
    nx,nz,nf,c=cfg
    nf*=refine
    grid=np.rint(times*nf).astype(int)
    box=prepare(np.concatenate(v),nx,nz,1./nf,c)
    frames=[]
    stamp=0
    for wanted in grid:
        for _ in range(wanted-stamp):box.state=box.step(box.state)
        stamp=wanted
        frames.append(box.frame(box.state))
    u=torch.stack(frames,1)
    if not torch.isfinite(u).all()or u.abs().max()>3.:raise FloatingPointError((seeds[0],cfg))
    return u.numpy(),np.asarray(f),grid.astype(float)/nf,box.wall_error()

def timing():
    for k,c in enumerate(CONFIG):
        tic=time.perf_counter()
        u,f,t,r=episode(range(54,58),clock(72),c)
        cost=(time.perf_counter()-tic)/len(u)
        a=np.diff(u[:,-2:,8:12,8:12],axis=1).reshape(len(u),-1)
        print(k,c,"sec per cell",round(cost,4),"rms median",round(float(np.median(B.rms(a))),5),
              "max",round(float(np.abs(u).max()),5),"wall",r,flush=True)

if __name__=="__main__" and sys.argv[1]=="time":
    torch.set_num_threads(1)
    timing()

def generate(root,start,count,bs=4):
    from . import crosswave as C
    begun=time.perf_counter()
    for i in range(start,start+count):
        path=root/"bumpforce"/f"{i:04d}.npz"
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():raise FileExistsError(path)
        seeds=np.arange(bs,dtype="i8")+i*bs+34963205
        # Interleave frequencies after four unseen units per split.
        j=(i//4)%4 if i<16 else (i-16)%4
        times=clock(639635+i,regular=i%9==8)
        u,f,t,r=episode(seeds,times,CONFIG[j])
        x,d=C.project(u)
        if r>.00001:raise ValueError(r)
        np.savez(path,x=x,d=d,seed=seeds,flag=f,clock=t,cfg=j,res=r)
        if i%4==3 or i==start+count-1:
            print("bumpforce",i+1,(i+1-start)*4*bs,round(time.perf_counter()-begun,1),flush=True)

if __name__=="__main__" and sys.argv[1]=="build":
    torch.set_num_threads(1)
    generate(Path(sys.argv[2]),*map(int,sys.argv[3:]))
