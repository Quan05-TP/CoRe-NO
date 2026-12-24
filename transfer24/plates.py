"""Approximate no-slip Boussinesq population with latent initial perturbations.

Unit height and aspect four, Fourier in x, odd extension in z. Conservative
fluxes, de-aliasing, three-stage Runge-Kutta, half-step exponential
diffusion and a velocity projection. No public input or output ingested.
"""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.fft import fftfreq, rfftfreq, rfft2, irfft2, dctn


def area(n):
    x = np.arange(n)
    s = np.arange(20)[:,None]*n/20
    return (np.minimum(x+1,s+n/20)-np.maximum(x,s)).clip(0)/(n/20)


def normalize(f):
    a = f.min(axis=(-2,-1),keepdims=True)
    b = f.max(axis=(-2,-1),keepdims=True)
    return (f-a)/(b-a).clip(1.e-10)


def start(rng,b,nx,nz):
    # Superpose smooth and rough components in a Neumann cosine basis.
    # Randomize the background, slope, two anisotropies and roughness.
    # Draw an independent disturbance and background per trajectory.
    i,j = np.ogrid[:nx,:nz]
    def smooth():
        def u(a,b1): return rng.uniform(a,b1,(b,1,1))
        a = u(.35,2.4)
        c = u(.25,1.9)
        v = u(.9,2.7)
        modes = 1+(i*a)**2+(j*c)**2
        modes = (modes**(-.5*(v+1)))*rng.normal(size=modes.shape)
        modes[:,0,0] = 0.
        return normalize(dctn(modes,axes=(-2,-1),norm="ortho",type=3))
    z = j/(nz-1.)
    a = rng.uniform(-.02,.66,(b,1,1))
    bg = (1-a)*smooth()+a*(1-z)
    bg += rng.uniform(.01,.31,(b,1,1))*smooth()
    # Smoothly vary mapping from sampled input index to physical z.
    xi = (np.arange(nz))/(nz-1.)
    w = rng.uniform(0.,1.,(b,1))
    u = (xi+w*(np.arccos(1.-2.*xi)/np.pi-xi))*(nz-1)
    lo = np.floor(u).astype(int).clip(0,nz-2)
    t = u-lo
    gather = lambda k: np.take_along_axis(bg,k[:,None],axis=2)
    return gather(lo)*(1-t[:,None])+gather(lo+1)*t[:,None]


class Plates:
    def __init__(self,seed,b=4,nx=64,nz=40,dt=.025,filter_strength=1.4):
        if nx%2 or nz%2 or nz<40 or nx<40:
            raise ValueError("spectral size")
        self.nx,self.nz,self.dt = nx,nz,dt
        self.wx,self.wz = area(nx).astype("f4"),area(nz//2).astype("f4")
        self.z = (np.arange(nz//2,dtype="f4")+.5)/(nz//2)
        self.mirror = (-np.arange(nx))%nx
        rng = np.random.default_rng(seed)
        p = np.log10(2.e6)+rng.uniform(-.27,.21,b)
        pr = np.exp(rng.uniform(-.26,.26,b))
        self.law = np.stack([p,pr],1)
        kappa = 10.**(-p/2.)*pr**(-.5)
        ix,iz = fftfreq(nx,1./nx)[:,None],rfftfreq(nz,1./nz)[None]
        x = np.pi*ix/2.
        z = np.pi*iz
        d = x*x+z*z
        keep = (abs(ix)<nx/3)&(iz>0)&(iz<nz/3)
        self.x,self.h = [(1j*a*keep).astype("c8")for a in (x,z)]
        self.vel = (np.stack([self.h,-self.x])/d.clip(1.e-10)).astype("c8")
        self.force = np.stack([self.x,self.vel[1]])
        high = ((ix*3/nx)**2+(iz*3/nz)**2)**4
        diff = np.stack([pr*kappa,kappa],1)[:,:,None,None]*d
        self.diss = (np.exp(-dt*.5*(diff+filter_strength*high))*keep).astype("f4")
        basis = np.stack([self.h.imag*(iz%2==i)for i in range(2)],-1)
        self.trace = (basis!=0)*self.vel[0].imag[...,None]
        self.lift = basis/(basis*self.trace).sum(1,keepdims=True).clip(1.e-10)
        initial = start(rng,b,nx,nz//2+1)
        anomaly = initial[:,:,1:-1] - (1.-np.arange(1,nz//2)/(nz//2))
        theta = np.zeros((b,nx,nz),np.float32)
        theta[:,:,1:nz//2] = anomaly
        theta[:,:,nz//2+1:] = -anomaly[:,:,::-1]
        field = rfft2(theta)*keep
        self.initial = initial.astype("f4")
        self.state = np.stack([np.zeros_like(field),field],1)

    def rhs(self,q):
        u,w,a,t = irfft2(np.concatenate([q[:,:1]*self.vel,q],1)).transpose(1,0,2,3)
        flux = rfft2(np.stack([u*a,u*t,w*a,w*t],1),overwrite_x=True)
        return q[:,::-1]*self.force-flux[:,:2]*self.x-flux[:,2:]*self.h

    def enforce(self,q):
        q = .5*(q-q[:,:,self.mirror].conj())
        v = q[:,0]
        for i in (0,1):
            v -= (v*self.trace[:,:,i]).sum(-1,keepdims=True)*self.lift[:,:,i]
        return q

    def step(self):
        # Three stages of SSPRK, bracketed by exact half diffusion.
        d = self.dt
        q = self.state*self.diss
        a = q+d*self.rhs(q)
        b = .75*q+.25*(a+d*self.rhs(a))
        self.state = self.enforce(((1/3)*q+(2/3)*(b+d*self.rhs(b)))*self.diss)

    def frame(self):
        v = irfft2(self.state[:,1])
        z = self.nz//2
        t = .5*(v[:,:,:z]+v[:,:,1:z+1])+(1.-self.z)
        return (self.wx@t)@self.wz.T

    def no_slip(self):
        v = irfft2(self.state[:,:1]*self.vel)
        return np.abs(v[...,::self.nz//2]).max()


def simulate(seed,b=4,nx=64,nz=40,sub=16,nt=100):
    rng = np.random.default_rng(seed+771)
    stride = rng.uniform(.424,.578)
    sim = Plates(seed,b,nx,nz,stride/sub)
    cache = np.empty((b,nt,20,20),dtype="f4")
    clock = np.arange(nt)*sub + rng.integers(-1,2,nt)
    clock[0] = 0
    for i in range(nt):
        if i:
            for _ in range(clock[i]-clock[i-1]):
                sim.step()
        cache[:,i] = sim.frame()
    v = sim.no_slip()
    if v > 1.e-5 or not np.isfinite(cache).all() or np.max(np.abs(cache))>3.:
        raise FloatingPointError((seed, nx,nz,sub,v))
    return cache,sim.initial,sim.law,clock*sim.dt,v


def build(path,start,count,b=4,nx=64,nz=40,sub=16):
    path.mkdir(exist_ok=True,parents=True)
    tic = time.perf_counter()
    for i in range(start,start+count):
        file = path/f"draw{i:05d}.npz"
        if file.exists():
            raise FileExistsError(file)
        seed = 87536489 + 1367*i
        z,a,r,t,e = simulate(seed,b,nx,nz,sub)
        np.savez(file,trajectory=z,initial=a,law=r,time=t,seed=seed,sub=sub,nx=nx,nz=nz)
        if not (i-start)%5:
            print(i,b,nx,nz,sub,round(time.perf_counter()-tic,2),round(float(e),8),
                  round(float(z.std()),4),round(float(np.diff(z,axis=1).std()),4),flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]),*map(int,sys.argv[2:]))
