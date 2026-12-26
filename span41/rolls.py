"""A common prior of synthetic buoyant rolls, without reading field archives.

Use the no-slip two-dimensional Galerkin equations with stochastic roll
numbers, temperature spectra, amplitude, distortion and mean shear. Sample
different views, timesteps and passage phases in each realization. These
are finite-time, deliberately coarse trajectories for training only.
"""
import math
import numpy as np
from numpy.polynomial import chebyshev as C
import torch
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    # Workers launch with OMP/MKL/OPENBLAS_NUM_THREADS=1.
    from contextlib import nullcontext as threadpool_limits
from pulse38 import boussinesq as B
from inverse29.generators import grid
from escape30 import curriculum


class Layer:
    def __init__(self,ra,dt,device="cuda",size=(64,96),dtype=torch.float32):
        with threadpool_limits(1):
            c=B.Channel(ra,dt,size)
        self.c,self.ra,self.dt,self.device,self.dtype=c,ra,dt,torch.device(device),dtype
        self.tensor=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=dtype)
        self.n,self.m,self.nx=c.n,c.m//2,c.nx
        for key in ("mv","mt","mu","su","sv","st"):
            setattr(self,key,self.tensor(getattr(c,key)))
        self.k=self.tensor(c.k.imag)
        self.inv=(self.k>0)/self.k.clamp_min(1.)
        a=self.tensor(np.concatenate([c.B,c.H,c.R],0))
        b=self.tensor(np.concatenate([c.D,c.F],0))
        self.velocity,self.thermal=a,b
        for key in ("Dt","Bt","Ht","D"):
            setattr(self,key,self.tensor(getattr(c,key)))
        # Physical columns are evaluated by an exact trigonometric map,
        # avoiding complex matrix multiplication and FFT plan overhead.
        r=np.arange(c.m//2)[:,None]*np.arange(c.nx)*(2.*math.pi/c.nx)
        real=np.stack([np.cos(r),-np.sin(r)],axis=1)
        f=real.copy()*2.
        f[0]=real[0]
        self.synthesis=self.tensor(f.reshape(c.m,c.nx))
        self.analysis=self.tensor(real.reshape(c.m,c.nx).T/c.nx)
        self.views={}
        for nz in (20,30,40,60):
            z=np.linspace(-1.,1.,nz+1)
            integ=C.chebvander(z,c.n)@C.chebint(c.cd)
            j=(nz-20)//2
            vert=np.diff(integ,axis=0)[j:j+20]*(nz/2.)
            q=np.arange(self.m)/(nz*3)
            h=np.arange(nz*3)[None]+.5
            t=2.*math.pi*q[:,None]*h
            hor=np.stack([np.cos(t),-np.sin(t)],axis=1)*np.sinc(q)[:,None,None]
            hor[1:]*=2.
            mean=-.25*(z[:-1]+z[1:])[j:j+20,None]
            self.views[nz]=(self.tensor(vert),self.tensor(hor.reshape(c.m,nz*3)),self.tensor(mean))
        loc=grid("Thermal1Now")
        loc[:,:2]+=9.5
        assert np.array_equal(loc,np.rint(loc))
        self.xyz=torch.tensor(loc,device=device,dtype=torch.long)

    def random(self,seed,batch,pairs=False):
        z=self.c.z[:,None]
        rng=np.random.default_rng(seed)
        states=[]
        for j in range(batch):
            even=(j%4!=3) if not pairs else (j%16!=15)
            # Random-phase jets, independent of any archived initial state.
            m=rng.choice([1,2,2,2,2,3,4]) if not even else rng.choice([2,2,2,4])
            if pairs and j%8!=7:m=2
            speed=rng.uniform(.21,.83)
            phase=rng.uniform(-math.pi,math.pi)
            shape=rng.uniform(.012,.21)
            pl=np.sinh(z/shape)/math.sinh(1./shape)
            shear=rng.normal(0.,.27)
            h=self.c.Dt@((1.-z*z)[:,0]*z[:,0]*shear)
            th=np.zeros((len(z),self.m),complex)
            w=np.zeros_like(th)
            th[:,0]=(.5*(z-pl)*rng.uniform(.55,1.02)).ravel()
            a=1.-z*z
            b=a**2
            crest=rng.uniform(0.,2.)
            twist=rng.normal(0.,.25)
            wave=.5*np.exp(1j*(phase+twist*z))
            w[:,m]=(speed*b*wave).ravel()
            th[:,m]=(rng.uniform(.038,.16)*a*wave*(1.+crest*z*z*2.)).ravel()
            for k in range(2 if even else 1,15,2 if even else 1):
                vec=rng.standard_normal((6,2))@np.array([1.,1j])
                p=(C.chebvander(z[:,0],5)@vec[:,None])*.12/(k**.64)
                w[:,k]+=(speed*rng.uniform(.1,.45)*b*p).ravel()
                th[:,k]+=(rng.uniform(.018,.19)*a*p).ravel()
            states.append((self.c.Bt@w,h,self.c.Dt@th))
        return tuple(self.tensor(x) if not np.iscomplexobj(x) else
                     self.tensor(np.stack([x.real,x.imag],-1).reshape(batch,x.shape[1],-1))
                     for x in (np.stack(v) for v in zip(*states)))

    def times_i(self,x,w):
        a,b=x.unflatten(-1,(self.m,2)).unbind(-1)
        return torch.stack((-b*w,a*w),-1).flatten(-2)

    def forces(self,state):
        v,m,a=state
        W,H,R=(self.velocity@v).chunk(3,dim=1)
        T,F=(self.thermal@a).chunk(2,dim=1)
        U=self.times_i(H,self.inv)
        Z=self.times_i(R,self.inv)-self.times_i(W,self.k)
        base=(self.thermal@m.T).T.unsqueeze(-1)
        u,c=base.chunk(2,1)
        comp=torch.cat((W,U,Z,self.times_i(T,self.k),F),1)
        w,j,l,tx,tz=(comp@self.synthesis).chunk(5,1)
        j=j+u
        l=l+c
        vel,temp,heat=(torch.cat((l*j,-l*w,-j*tx-w*tz),1)@self.analysis).chunk(3,1)
        f=(self.Bt@(vel+T))*self.k.square().repeat_interleave(2,-1)
        f=f-self.times_i(self.Ht@temp,self.k)
        return f,temp[:,:,0]@self.Dt.T,self.Dt@(heat+.5*W)

    def evolve(self,S,M,x,f):
        n,c=x.shape[:2]
        def fold(y):
            return y.reshape(n,c,self.m,2).permute(2,1,0,3).reshape(self.m,c,n*2)
        z=S@fold(x)+self.dt*(M@fold(f))
        return z.reshape(self.m,c,n,2).permute(2,1,0,3).reshape(n,c,-1)

    def step(self,state,past):
        v,m,a=state
        f=self.forces(state)
        p,q,r=f if past is None else tuple(1.5*w-.5*u for w,u in zip(f,past))
        return (self.evolve(self.sv,self.mv,v,p),
                m@self.su.T+self.dt*(q@self.mu.T),
                self.evolve(self.st,self.mt,a,r)),f

    def read(self,state,nz):
        a,b,c=self.views[nz]
        return (a@state[2])@b+c

    def summary(self,state):
        v,h,t=state
        a=self.read(state,60)
        mass=(a-a.mean(-1,True)).square().mean((-1,-2)).sqrt()
        return [float(j) for j in (v.abs().max(),h.abs().max(),t.abs().max(),
                a.abs().max(),mass.mean(),mass.amin(),mass.amax())]

    def test(self,n=3,steps=12):
        assert self.dtype==torch.float64
        def unpack(state):
            v,m,t=[a.cpu().numpy() for a in state]
            c=lambda u:u[...,::2]+1j*u[...,1::2]
            return list(zip(c(v),m,c(t)))
        state=self.random(41081,n)
        old=unpack(state)
        previous=[None]*n
        past=None
        for j in range(steps):
            states=[self.c.step(u,r) for u,r in zip(old,previous)]
            old,previous=zip(*states)
            state,past=self.step(state,past)
            for s,r in zip(unpack(state),old):
                for a,b in zip(s,r):
                    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=1.e-9)
        for nz in self.views:
            z=(nz-20)//2
            a=np.stack([self.c.cells(s,nz,3*nz)[z:z+20]-1.5 for s in old])
            np.testing.assert_allclose(self.read(state,nz).cpu().numpy(),a,atol=1.e-10)
        print("trajectory and integrated crops verified",n,steps,flush=True)


@torch.no_grad()
def trajectories(layer,seed,batch=32,cycles=24,phases=32,burn=2170,pairs=False):
    """Two periodic grid scales x two report spacings per draw.

    Cycles sample different report centers. A quartet always refers to
    one physical center up to rounding each periodic longitude to the
    nearest cell boundary. Perturbation signs and offsets are shared.
    """
    rng=np.random.default_rng(12345+seed)
    state=layer.random(seed,batch,pairs)
    past=None
    i,j,t=layer.xyz.T
    results=[]
    side=batch*phases
    case=torch.arange(batch,device=i.device).repeat_interleave(phases)[:,None]
    views=((20,60),(30,60),(20,40),(30,40),(20,60),(20,40))
    clocks=((4,20),(4,10),(10,20),(3,16),(7,25),(5,12))
    if pairs:
        views=((20,60),(30,60),(20,30),(20,60),(20,30),(30,60))
        clocks=((4,20),(4,10),(10,20),(4,18),(6,20),(8,13))
    for _ in range(burn):
        state,past=layer.step(state,past)
    for l in range(cycles):
        k=int(rng.integers(len(views)))
        r=int(rng.integers(len(clocks)))
        nz=views[k]
        gaps=tuple(round(g*.0075/layer.dt) for g in clocks[r])
        age=4*max(gaps)
        need=sorted({int(age+g*u) for g in gaps for u in range(-4,3)})
        idx={x:p for p,x in enumerate(need)}
        frames={z:[] for z in nz}
        for step in range(need[-1]+1):
            if step in idx:
                for z in nz:
                    frames[z].append(layer.read(state,z))
            state,past=layer.step(state,past)
        views4=[]
        phi=(rng.uniform(size=(batch,1))+np.arange(phases)/phases)%1.
        for z in nz:
            q=torch.stack(frames[z],dim=1)
            center=torch.tensor(np.rint(phi*3*z),device=i.device,dtype=torch.long).reshape(side,1)
            jj=(center-10+j).remainder(3*z)
            for h in gaps:
                ix=torch.tensor([idx[age+g*h]for g in range(-4,3)],device=i.device)
                views4.append(q[case,ix[t+4],i,jj])
        v=torch.stack(views4,1)
        shift=layer.tensor(rng.uniform(.16,1.52,size=(side,1,1)))
        gain=layer.tensor(np.exp(rng.uniform(-.72,1.1,size=(side,1,1))))
        if l%3==2:
            gain=gain*layer.tensor(rng.choice([-1.,1.],size=(side,1,1)))
        z=v*gain+shift
        results.append(torch.cat([z[:,:,:75],z[:,:,75:235]-z[:,:,235:]],-1))
    out=torch.cat(results)
    assert out.shape==(batch*phases*cycles,4,235)
    assert torch.isfinite(out).all() and out.abs().max()<8.,(layer.ra,seed,int((~torch.isfinite(out)).sum()),float(torch.nan_to_num(out).abs().max()))
    return out


def bank(device="cuda",role=0,seed=413009,small=False,pairs=False):
    # Calibration / independent simulator controls may never reuse a training path.
    assert role in range(5)
    rows=[]
    with curriculum.exact(),threadpool_limits(1):
        values=(1.3e4,1.4e5,8.e5) if not pairs else (1.e4,1.e5,1.e6)
        for j,ra in enumerate(values):
            layer=Layer(ra,.005,device)
            kwargs={} if role==0 else dict(batch=12,cycles=4,phases=4,burn=2300)
            if pairs:
                kwargs.update(pairs=True,burn=(6200,6200,4850)[j] if role==0 else (5700,5500,4600)[j])
            if small:kwargs.update(batch=3,phases=3,cycles=2,burn=16)
            z=trajectories(layer,seed+role*101+13*j,**kwargs)
            rows.append(z)
    return torch.cat(rows)
