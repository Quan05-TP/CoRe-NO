"""Paired nonlinear tests at fixed Rayleigh and Prandtl numbers.

Vary the initial, unobserved velocity only. This is an offline numerical
construction that uses target derivatives to exhibit difficult pairs.
No member of the pair is used to fit a forecast. Any claim of
indistinguishability specifies a sensor tolerance on the reported grid.
"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import clock_test as C,plan as A
from escape30 import curriculum


def rms(v):
    return np.sqrt(np.mean(np.square(v),axis=-1))


def measured():
    a=A.I.sites()[A.I.arrays()[A.MODE]]
    assert len(a)==75 and (a[:,2]>=-4).all() and a[:,2].max()==0
    assert not np.any(np.all((a[:,:2]>=5)&(a[:,:2]<15),1))
    return tuple(a[:,[2,0,1]].T.astype(int)+np.array([[4],[0],[0]]))


def sensitive(Y,X,frac=2.e-4):
    # Rows are output coordinates, columns are velocity coefficients.
    # Work in coefficient units. This is an initialization only.
    u,s,v=np.linalg.svd(X,full_matrices=True)
    n=np.sum(s>frac*s[0])
    Z=v[n:].T
    B=Y@Z
    a,b,c=np.linalg.svd(B,full_matrices=False)
    delta=Z@c[0]
    h=v[:n].T@np.diag(1./s[:n])@u[:,:n].T
    return delta,h,(int(n),s[0],s[n-1],b[0],np.linalg.norm(B)/np.linalg.norm(Y))


class Twins:
    def __init__(self,seed,side=24,h=16,batch=32,columns=112,step=.0125,
                 warm=800,stride=40,device="cuda"):
        self.n=columns
        self.batch=batch
        self.s=C.Reference(batch,device,int(seed),side,h)
        self.device=device
        self.step=step
        self.stride=stride
        self.dim=side,h
        self.warm=warm
        self.seed=seed
        self.stamp=self.s.time
        self.stamp.fill_(step)
        self.s.reset()
        self.stamp.fill_(step)
        # Fix one warm state in the bank. Every forward evaluation
        # below uses identical parameters and this same temperature.
        for _ in range(warm):self.s.step()
        self.origin=self.s.q[0].clone()
        self.scale=float(self.s.real(self.origin[None,:3]).square().mean().sqrt())
        assert self.scale>.001 and self.scale<2.
        self.modes=self.directions()
        # Jacobian rows for the *exterior* readings and the target.
        self.grid=measured()

    def directions(self):
        s=self.s
        b=self.batch
        v=[]
        g=torch.Generator(device=s.device).manual_seed(int(self.seed)+1093)
        # The same physical vector basis for horizontal and vertical
        # probes. It spans smooth solenoidal disturbances at many scales.
        for j in range(0,self.n,b):
            noise=torch.randn((b,3,*s.grids),device=s.device,generator=g)
            q=s.forward(noise)
            d=s.k.square().sum(1,keepdim=True)
            q=q*(1.+d*.045).pow(-1.15)
            # The trace correction is defined only on the solenoidal subspace.
            q=s.project(q*s.filter)
            state=torch.cat([q,torch.zeros_like(q[:,:1])],1)
            v.append(s.close(s.evenodd(state))[:,:3][:min(b,self.n-j)])
        z=torch.cat(v)
        # Whiten the kinetic-energy norm over the complete volume.
        # Use Parseval weights on the vertical half spectrum.
        weights=torch.ones_like(s.H)
        weights[1:-1]=2.
        a=torch.view_as_real(z*weights.sqrt()).flatten(1)
        gram=(a.double()@a.double().T)/(3.*np.prod(s.grids)**2)
        L=torch.linalg.cholesky(gram)
        V=torch.linalg.inv(L).float()@torch.view_as_real(z).flatten(1)
        modes=torch.view_as_complex(V.view(*z.shape,2).contiguous())
        for block in modes.split(b):
            s.q.zero_()
            s.q[:len(block),:3].copy_(block)
            assert max(s.error())<5.e-5,s.error()
        return modes

    def relative(self,alpha):
        delta=torch.tensor(np.asarray(alpha),device=self.device,dtype=torch.float32)
        row=delta@torch.view_as_real(self.modes).flatten(1)
        return torch.view_as_complex(row.view(len(delta),*self.modes.shape[1:],2).contiguous())

    def fields(self,weights,all_views=False):
        s=self.s
        result=[]
        for j in range(0,len(weights),self.batch):
            v=weights[j:j+self.batch]
            n=len(v)
            s.q.copy_(self.origin)
            s.q[:n,:3].add_(self.relative(v))
            frames=[]
            # Test the initial traces too, before integration corrects them.
            assert max(s.error())<5.e-5,s.error()
            for k in range(7):
                if k:
                    for _ in range(self.stride):s.step()
                frames.append(s.views()[:n,::2].clone())
            a=torch.stack(frames,2)
            assert torch.isfinite(a).all() and a.abs().max()<4.
            assert max(s.error())<5.e-5
            result.append(a.cpu().numpy().astype(float))
        a=np.concatenate(result)
        if all_views:return a
        return self.reduce(a)

    def reduce(self,a):
        t,i,j=self.grid
        x=a[:,:,t,i,j]
        y=(a[:,:,6]-a[:,:,5])[:,:,8:12,8:12].reshape(*a.shape[:2],16)
        assert x.shape==(*a.shape[:2],75)
        return np.concatenate([x,y],2)

    def probe(self,eps=.012):
        c=self.n
        scale=eps*self.scale
        basis=np.eye(c)*scale
        v=self.fields(np.concatenate([basis,-basis]))
        assert v.shape==(2*c,2,91)
        self.jac=(v[:c]-v[c:]).transpose(1,2,0)/(2.*scale)
        # The earliest readings never change when the temperature
        # initial condition is held fixed.
        assert (self.jac[:,np.flatnonzero(self.grid[0]==0)]==0.).all()
        return self.jac

    def solve(self,amplitudes,iterations=4,frac=2.e-4):
        z=np.asarray(amplitudes)*self.scale
        init=[]
        inverse=[]
        meta=[]
        for J in self.jac:
            d,h,m=sensitive(J[75:],J[:75],frac)
            init.append(d)
            inverse.append(h)
            meta.append(m)
        q=np.stack(init)
        inv=np.stack(inverse)
        n=len(z)
        alpha=q[:,None,:]*z[None,:,None]
        orient=np.arange(2).repeat(n)
        def evaluate(a):
            c=a.reshape(2*n,-1)
            sides=np.concatenate([c,-c])
            pair=self.fields(sides,True).reshape(2,len(c),2,7,20,20)
            f=pair[:,np.arange(len(c)),orient].reshape(2,2,n,7,20,20)
            # A fresh evaluation of the fully nonlinear trajectories.
            v=self.reduce(f.reshape(-1,1,7,20,20)).reshape(2,2,n,91)
            return f,v
        records=[]
        for i in range(iterations+1):
            f,v=evaluate(alpha)
            g=(v[0]-v[1])*.5
            dx,dy=g[:,:,:75],g[:,:,75:]
            h=rms(dx)
            peak=np.abs(dx).max(-1)
            floor=rms(dy)
            scale=rms(v[:,:,:,75:]).mean(0)
            ratio=floor/scale.clip(1.e-12)
            records.append((alpha.copy(),f,h,peak,floor,scale,ratio))
            if i==iterations:break
            # A damped chord iteration, reusing the derivative at
            # the common origin. Cap the change in initial kinetic norm.
            corr=(dx@inv.transpose(0,2,1))
            c=np.linalg.norm(corr,axis=2)
            factor=np.minimum(.8,.3*z[None]/np.maximum(c,1.e-16))
            alpha=alpha-factor[:,:,None]*corr
            alpha=alpha*(z[None,:,None]/np.linalg.norm(alpha,axis=2,keepdims=True))
        return records,np.asarray(meta)

    def run(self,amplitudes=(.01,.03,.07,.12,.18,.28),iterations=4):
        self.probe()
        rows,stats=self.solve(amplitudes,iterations)
        alpha,pairs,h,peak,floor,scale,ratio=map(np.stack,zip(*rows))
        return dict(alpha=alpha,pairs=pairs,rms=h,peak=peak,half=floor,reference=scale,
                    ratio=ratio,meta=stats,seed=self.seed,interval=self.stride*self.step,
                    step=self.step,side=self.dim[0],height=self.dim[1],warm=self.warm,
                    columns=self.n,batch=self.batch,speed=self.scale,amplitudes=amplitudes)


def run(source,seed,**opts):
    torch.set_num_threads(1)
    with threadpool_limits(1),torch.no_grad(),curriculum.exact():
        sim=Twins(seed,**opts)
        z=sim.run()
        print("meta",z["meta"].round(5).tolist(),z["speed"],flush=True)
        for label in ("rms","peak","ratio"):
            print(label,np.round(z[label][-1,:,:],6).tolist(),flush=True)
        assert np.isfinite(z["pairs"]).all()
        with source.open("wb")as f:np.savez(f,**z)
