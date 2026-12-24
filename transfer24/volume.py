"""High-resolution transfer experiment with *simulated* velocity labels.

One realization of the slowly varying background per group. Reuse no
public initial sample. Randomize the length scales in index space and
the amount of forcing. Vary grid, drag and sampling around the nominal law.
"""
from pathlib import Path
import time, sys
import numpy as np
from scipy.fft import irfft2, rfft2
from . import plates as P

BASE = 4908531


def latent(rng,b,nx,nz):
    # Inverse map to the input grid of a Chebyshev prior.
    x = np.linspace(-1.,1.,nx)
    z = np.arccos(1.-np.linspace(0.,2.,nz+1))/np.pi*2.-1.
    def kernel(t,scale):
        d = (t[:,None]-t[None,:])/scale
        mat = np.exp(-.5*d*d)
        return np.linalg.cholesky(mat+np.eye(len(t))*1.e-11)
    def draw(n,lx,lz):
        w = rng.standard_normal((n,nx,nz+1))
        return P.normalize(kernel(x,lx)@w@kernel(z,lz).T)
    k = 10**rng.uniform(-1.,.18)
    v = draw(1,k*rng.uniform(.45,2.5),k*rng.uniform(.50,4.))
    s = 10**rng.uniform(-1.5,-.23)
    w = draw(b,s*rng.uniform(.65,1.8),s*rng.uniform(.6,2.))
    return v+w*rng.uniform(.14,.28,(b,1,1))


class Volume(P.Plates):
    def __init__(self,seed,b,nx,nz,sub):
        rng = np.random.default_rng(seed+403)
        stride = rng.uniform(.475,.523)
        p = rng.uniform(-.066,.06)
        super().__init__(seed,b,nx,nz,stride/sub,rng.uniform(.12,.63))
        # Keep the stencil and the wall operator. Narrow the distribution
        # of the thermodynamic coefficients around the nominal law.
        self.law[:,0] = np.log10(2.e6)+p
        self.law[:,1] = rng.uniform(.94,1.06,b)
        ix,iz = P.fftfreq(nx,1./nx)[:,None],P.rfftfreq(nz,1./nz)[None]
        d = (np.pi*ix/2.)**2+(np.pi*iz)**2
        keep = (abs(ix)<nx/3)&(iz>0)&(iz<nz/3)
        high = ((ix*3/nx)**2+(iz*3/nz)**2)**4
        pr = self.law[:,1]
        kappa = (10.**self.law[:,0]*pr)**(-.5)
        diff = np.stack([pr*kappa,kappa],1)[:,:,None,None]*d
        self.diss = (np.exp(-self.dt*.5*(diff+rng.uniform(.11,.59)*high))*keep).astype("f4")
        initial = latent(rng,b,nx,nz//2)
        if seed%4==0:
            initial = P.start(rng,b,nx,nz//2+1)
        self.initial = initial.astype("f4")
        theta = np.zeros((b,nx,nz),np.float32)
        theta[:,:,1:nz//2] = initial[:,:,1:-1]-(1.-np.arange(1,nz//2)/(nz//2))
        theta[:,:,nz//2+1:] = -theta[:,:,1:nz//2][:,:,::-1]
        self.state[:,1] = rfft2(theta)*keep

    def flow(self):
        # Output Cartesian velocity and subcell heat covariance on a
        # uniform grid. Respect the native wall coordinate quadrature.
        temp = irfft2(self.state[:,1:2])
        vel = irfft2(self.state[:,:1]*self.vel)
        m = self.nz//2
        t = temp[:,:,:,:m+1]+(1.-np.arange(m+1,dtype="f4")/m)
        u = vel[:,:,:,:m+1]
        def pool(a):
            return (self.wx@(.5*(a[:,:,:,1:]+a[:,:,:,:-1])))@self.wz.T
        y = pool(t)
        v = pool(u)
        return y[:,0],np.concatenate([v,pool(t*u)-v*y],1)


def simulate(seed,b=4,nx=120,nz=80,sub=33,nt=100):
    sim = Volume(seed,b,nx,nz,sub)
    state = np.empty((b,nt,20,20),np.float32)
    # Use half precision only for labels that are never observed.
    flux = np.empty((b,nt,4,12,12),np.float16)
    clock = np.arange(nt)*sub
    for j in range(nt):
        if j:
            for _ in range(sub):
                sim.step()
        t,v = sim.flow()
        state[:,j] = t
        flux[:,j] = v[:,:,4:16,4:16]
    e = sim.no_slip()
    if (e>1.e-5 or not np.isfinite(state).all() or not np.isfinite(flux).all()
            or np.max(np.abs(state))>3.):
        raise FloatingPointError((seed,nx,nz,sub,e))
    return dict(trajectory=state,initial=sim.initial,flux=flux,law=sim.law,
                time=clock*sim.dt,wall=e,nx=nx,nz=nz,seed=seed,sub=sub)


def generate(path,start,step,stop,nx=120,nz=80,sub=33):
    path.mkdir(parents=True,exist_ok=True)
    tic = time.perf_counter()
    for i in range(start,stop,step):
        file = path/f"draw{i:05d}.npz"
        seed = BASE+i*7351
        if file.exists():
            with np.load(file,allow_pickle=False) as z:
                if (int(z["seed"])!=seed or z["trajectory"].shape!=(4,100,20,20)
                        or int(z["nx"])!=nx or int(z["nz"])!=nz or int(z["sub"])!=sub):
                    raise ValueError(file)
            continue
        out = simulate(seed,4,nx,nz,sub)
        tmp = file.with_suffix(".partial.npz")
        np.savez(tmp,**out)
        tmp.replace(file)
        t = out["trajectory"]
        print(i,seed,nx,nz,round(time.perf_counter()-tic,2),round(float(out["wall"]),8),
              round(float(t.std()),4),round(float(np.diff(t,axis=1).std()),4),flush=True)


if __name__=="__main__":
    generate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
