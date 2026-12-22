"""Thermal forcing prior on a rectangular domain using sine Galerkin lifting.

For T=1-z+theta and zero wall-normal velocity, the weak sine coefficient
of d_zz theta is -k_z^2 theta_hat + 2 k_z g(x) for a temperature offset
g(x) at z=0. The odd extension has DFT coefficient -i*nz/2 times the
sine amplitude. We integrate the resulting forced vorticity system.
This is a finite-resolution prior with a high-frequency filter, not DNS.
"""
import math,time,sys
import numpy as np
from pathlib import Path
import torch
from observatory.h15 import rolls,pack
from .cases import PLANS

class Domain(rolls.PlateBox):
    def __init__(self,batch,nx,nz,seed,device="cuda",dt=.02,aspect=4.,filter_strength=1.3):
        self.dt=dt
        self.n=nz
        self.batch=batch
        self.wall=False
        self.nx=nx
        generator=torch.Generator(device=device).manual_seed(seed)
        def u(a,b):return a+(b-a)*torch.rand((batch,),device=device,generator=generator)
        ix=torch.fft.fftfreq(nx,1/nx,device=device)[:,None]
        iz=torch.fft.rfftfreq(nz,1/nz,device=device)[None,:]
        k=ix*(2*math.pi/aspect)
        l=iz*math.pi
        d=k*k+l*l
        cut=(ix.abs()<nx/3)&(iz>0)&(iz<nz/3)
        self.dx=(1j*k*cut)[None]
        self.dz=(1j*l*cut)[None]
        self.v=torch.stack((self.dz[0],-self.dx[0]),0)/d.clamp_min(1.e-5)
        self.force=torch.stack((self.dx[0],self.v[1]),0)
        lr=u(5.88,6.68)
        pr=10**u(-.12,.12)
        cap=u(.008,.068)
        center=u(.1,.9)
        width=u(.06,.34)
        kappa=10**(-lr/2.)*pr.rsqrt()
        self.truth=torch.stack((lr,pr,center,width,cap),1)
        self.mirror=(-torch.arange(nx,device=device))%nx
        diss=torch.stack([pr*kappa,kappa],1)[:,:,None,None]*d
        high=((ix*3/nx)**2+(iz*3/nz)**2)**4
        self.half=torch.exp(-dt*.5*(diss+filter_strength*high))*cut
        self.state=torch.zeros((batch,2,nx,nz//2+1),dtype=torch.complex64,device=device)
        x=torch.arange(nx,device=device)/nx
        self.drive=cap[:,None]*torch.exp(-.5*((x-center[:,None])/width[:,None]).square())
        G=torch.fft.fft(self.drive)
        self.S=(-nz*kappa[:,None,None]*G[:,:,None])*self.dz
        basis=torch.stack([self.dz[0].imag*(iz%2==i)for i in (0,1)],-1)
        self.trace=(basis!=0)*self.v[0].imag[...,None]
        self.lift=basis/(basis*self.trace).sum(1,keepdim=True).clamp_min(1.e-9)
        self.wx=rolls.weights(nx,device)
        self.wz=rolls.weights(nz//2,device)
        self.z=(torch.arange(nz//2,device=device)+.5)/(nz//2)

    def rhs(self,q):
        val=super().rhs(q)
        val[:,1]+=self.S
        return val

    def frame(self,q):
        u=torch.fft.irfft2(q[:,1].contiguous())
        v=.5*(u[:,:,:self.n//2]+u[:,:,1:self.n//2+1])
        # End point of the physical bottom cell has the prescribed temperature.
        v[:,:,0]+=.5*self.drive
        return (self.wx@(v+1.-self.z))@self.wz.T

def episode(box,stride,step,jitter,seed):
    # Jitter is at the batch level, independent of simulated states. Use
    # archive index as the observation clock for all methods.
    rng=np.random.default_rng(seed)
    times=[]
    x=[]
    want=set(-int(t) for name in PLANS for t in pack.layout(name)[:,2])
    for frame in range(1,29):
        elapsed=1.
        if frame>=12:elapsed+=jitter*float(rng.uniform(-.95,1.6))
        count=max(1,round(stride*elapsed))
        for s in range(count):step()
        times.append(count*box.dt*2.)
        if 26-frame in want or frame>26:
            x.append((frame,box.frame(box.state)))
    values=dict(x)
    y=(values[28]-values[27])[:,8:12,8:12].flatten(1)
    X={}
    for name in PLANS:
        a,b,t,_=pack.layout(name).T
        fields=torch.stack([values[k]for k in values],1)
        ids=[list(values).index(26+int(i))for i in t]
        X[name]=fields[:,ids,a,b]
    return X,y,times


def schedule(slot):
    return ((96,64,20,1.55),(120,80,24,1.25),
            (144,80,24,.77),(160,96,30,.78))[slot%4]

def simulate(root,slot,count=48,bs=256):
    torch.set_num_threads(1)
    target=root/"heated"
    target.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    # Rotate through all four grids on every card. Capture once per grid.
    g,grid=None,None
    dev=torch.cuda.Stream()
    dev.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(dev):
        for i in range(count):
            path=target/f"s{slot:02d}.{i:04d}.npz"
            if path.exists():continue
            config=schedule(slot+i//12)
            if config!=grid:
                g,grid=None,config
                nx,nz,stride,filter_strength=grid
                dt=1./(2*stride)
            seed=16000800+8*i+slot
            temp=Domain(bs,nx,nz,seed,dt=dt,filter_strength=filter_strength)
            if g is None:
                d=temp
                test=d.state.clone()
                for j in range(4):test=d.step(test)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=dev):
                    d.state.copy_(d.step(d.step(d.state)))
                g.replay()
                g.replay()
                torch.testing.assert_close(d.state,test,atol=1.e-4,rtol=.002)
            else:
                for name in ("drive","half","S","truth"):
                    getattr(d,name).copy_(getattr(temp,name))
            d.state.zero_()
            # Cadence perturbations occur in all partitions.
            rate=(.0,.08,.12,.17,.05,.14,.25,.2)[(slot+3*i)%8]
            step=stride+((3*i+slot*7)%5)-2
            X,y,t=episode(d,step,g.replay,rate,seed)
            seq=d.frame(d.state)
            wall=d.wall_error()
            if not (wall<.0001 and seq.abs().max()<3. and torch.isfinite(y).all() and
                    all(z.isfinite().all()for z in X.values())):raise ValueError((seed,wall))
            with path.with_suffix(".pending").open("wb")as f:
                np.savez(f,**{k:v.cpu().numpy()for k,v in X.items()},y=y.cpu().numpy(),
                    seed=seed,dt=t,wall=wall,grid=[nx,nz],parameters=d.truth.cpu().numpy())
            path.with_suffix(".pending").replace(path)
            if i%4==0 or i==count-1:
                print("HEAT",slot,i,round(time.monotonic()-start,3),wall,float(y.std()),flush=True)
    print("HEATED COMPLETE",slot,flush=True)

if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
