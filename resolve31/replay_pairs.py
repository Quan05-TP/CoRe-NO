"""Independent double-precision replay from stored or rebuilt initial states.

No pair refinement uses any replay. High precision and step comparisons
start at the same post-warmup state. These are discrete witnesses and
no spatial convergence claim follows from a time step refinement.
"""
from pathlib import Path
from threadpoolctl import threadpool_limits
import torch
import numpy as np
import math
from . import velocity_pairs as V
from escape30 import curriculum


def snapshot(file,dest):
    q=np.load(file)
    n=int(q["side"])
    h=int(q["height"])
    b=int(q["batch"])
    opts=dict(batch=b,side=n,h=h,columns=int(q["columns"]),warm=int(q["warm"]))
    sim=V.Twins(int(q["seed"]),**opts)
    np.testing.assert_allclose(sim.scale,float(q["speed"]),rtol=1.e-7)
    a=q["alpha"][-1]
    alpha=a.reshape(-1,sim.n)
    v=sim.relative(np.concatenate([alpha,-alpha]))
    size=len(alpha)
    assert len(v)<=b
    origin=sim.origin[None].expand(len(v),-1,-1,-1,-1).clone()
    origin[:,:3]+=v
    assert torch.equal(origin[:,3],origin[:1,3].expand_as(origin[:,3]))
    amp=sim.s.real(v).square().mean((1,2,3,4)).sqrt()/sim.scale
    np.testing.assert_allclose(amp.cpu().numpy(),np.tile(q["amplitudes"],4),rtol=2.e-6)
    sim.s.q[:len(v)].copy_(origin)
    assert max(sim.s.error())<5.e-5,sim.s.error()
    vv=sim.fields(np.concatenate([alpha,-alpha]),True)
    rebuilt=select(vv)
    gap=float(np.abs(rebuilt-q["pairs"][-1]).max())
    if gap>2.e-6:raise ValueError(("reconstruction",gap))
    np.savez(dest,q=origin.cpu().numpy(),step=float(q["step"]),seed=int(q["seed"]),
         side=n,height=h,delta=float(q["interval"]),amp=q["amplitudes"],gap=gap)
    print("replay input",int(q["seed"]),gap,flush=True)


def select(v):
    # input starts with member, orientation, perturbation strength
    k=len(v)//2
    a=v.reshape(2,k,2,7,20,20)
    return a[:,np.arange(k),np.arange(k)//(k//2)].reshape(2,2,k//2,7,20,20)


def area(n):
    a=(np.arange(n)+1.)[None]
    b=(np.arange(20)*n/20.)[:,None]
    return (np.minimum(b+n/20.,a)-np.maximum(b,a-1.)).clip(0.)*20./n


class Replay:
    def __init__(self,start,hfactor=1,device="cuda",fast=True):
        q=np.load(start)
        n,h=int(q["side"]),int(q["height"])
        self.n,self.h=n,h
        self.dim=n,n,2*h
        self.value=torch.as_tensor(q["q"],device=device,dtype=torch.complex128)
        self.interval=float(q["delta"])
        self.steps=int(round(self.interval/float(q["step"])))*hfactor
        self.dt=self.interval/self.steps
        self.dims=(-3,-2,-1)
        def tensor(u):return torch.as_tensor(u,device=device,dtype=torch.double)
        v=np.fft.fftfreq(n,1./n)
        ell=np.arange(h+1)
        k=np.array(np.meshgrid(v,v,ell,indexing="ij"))
        l=k/np.array([n,n,2*h])[:,None,None,None]
        mask=3.*np.abs(l).max(0)<1.
        mask[0,0,0]=False
        self.mask=tensor(mask)
        f=k*(math.tau/np.array([3.9,3.9,2.]))[:,None,None,None]
        d=np.sum(f*f,axis=0)
        self.k=tensor(f)
        self.factor=tensor(1./np.maximum(d,.1))
        mu=np.array([.7,.7,.7,1.])/math.sqrt(.7*1.e5)
        visc=d*mu[:,None,None,None]+.27*np.sum((3.*l)**8,axis=0)
        self.damp=tensor(np.exp(-.5*self.dt*visc)*mask)
        self.sign=tensor([1.,1.,-1.,-1.])[:,None,None,None]
        self.rev=torch.as_tensor((-np.arange(n))%n,device=device)
        self.area=tensor(area(n))
        self.Z=tensor(area(h))
        self.level=tensor(1.-(np.arange(h)+.5)/h)
        # Build and invert the 2 by 2 tangential systems directly.
        self.trace=[]
        for j in range(2):
            pick=mask&(ell%2==j)
            weights=pick*(1.+(ell>0))
            a=weights.sum(2)
            b=(weights/np.maximum(.1,d)).sum(2)
            r=f[:2,:,:,0].transpose(1,2,0)
            gram=a[:,:,None,None]*np.eye(2)-b[:,:,None,None]*r[:,:,:,None]*r[:,:,None,:]
            gram[a==0]=np.eye(2)
            self.trace.append((tensor(pick),tensor(weights),tensor(np.linalg.inv(gram).transpose(2,3,0,1))))
        self.fast=fast

    def fft(self,v):
        return torch.fft.rfftn(v,dim=self.dims)

    def real(self,v):
        return torch.fft.irfftn(v,s=self.dim,dim=self.dims)

    def project(self,v):
        return v-self.k*self.factor*(self.k*v).sum(1,keepdim=True)

    def wall(self,v):
        a,t=v[:,:3],v[:,3:]
        p=a[:,:2]
        r=p
        for mask,w,inverse in self.trace:
            u=(p*w).sum(-1)
            g=inverse[:,0]*u[:,0:1]+inverse[:,1]*u[:,1:2]
            r=r-mask*g[...,None]
        return self.mask*torch.cat([self.project(torch.cat([r,a[:,2:]],1)),t],1)

    def rhs(self,v):
        vel,temp=v[:,:3],v[:,3:]
        ix,iy,iz=self.k
        a,b,c=vel.unbind(1)
        curl=1j*torch.stack([iy*c-iz*b,iz*a-ix*c,ix*b-iy*a],1)
        field=self.real(torch.cat([v,curl],1))
        z=field[:,:3]
        f=torch.linalg.cross(z,field[:,4:],dim=1)
        w=self.fft(torch.cat([f,z*field[:,3:4]],1))
        momentum=torch.cat([w[:,:2],w[:,2:3]+temp],1)
        heat=vel[:,2:3]-1j*(self.k*w[:,3:]).sum(1,keepdim=True)
        return torch.cat([self.project(momentum),heat],1)*self.mask

    def update(self):
        t=self.dt
        v=self.wall(self.damp*self.value)
        mid=self.wall(v+t*self.rhs(v))
        z=.5*self.damp*(v+mid+t*self.rhs(mid))
        flip=z.index_select(2,self.rev).index_select(3,self.rev).conj()
        self.value.copy_(self.wall(.5*(z+self.sign*flip)))

    def read(self):
        v=self.real(self.value[:,3:])[:,0,:,:,:self.h+1]
        T=.5*(v[...,1:]+v[...,:-1])+self.level
        z0=int(np.round(.64*self.h-1.))
        H=T[...,z0:z0+2].mean(-1)
        V=T[:,:,self.n//4,:]
        return torch.stack([self.area@H@self.area.T,self.area@V@self.Z.T],1)

    def run(self):
        update=self.update
        if self.fast and self.value.is_cuda:
            start=self.value.clone()
            st=torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3):self.update()
            torch.cuda.current_stream().wait_stream(st)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=st):self.update()
            self.value.copy_(start)
            update=graph.replay
        seq=[self.read()]
        for i in range(6):
            for j in range(self.steps):update()
            seq.append(self.read())
        allframes=torch.stack(seq,2)
        q=self.value
        div=(q[:,:3]*self.k).sum(1).abs().amax()/q.abs().amax()
        slip=self.real(q[:,:3])[...,::self.h].abs().max()
        assert max(float(div),float(slip))<1.e-9
        return select(allframes.cpu().numpy())


def main(folder,idx,factors=(1,2)):
    torch.set_num_threads(1)
    with threadpool_limits(1),torch.no_grad(),curriculum.exact():
        base=folder/f"pairs{idx}.npz"
        start=folder/f"origin{idx}.npz"
        if not start.exists():snapshot(base,start)
        for factor in factors:
            file=folder/f"replay{idx}_{factor}.npz"
            if file.exists():continue
            engine=Replay(start,factor)
            val=engine.run()
            del engine
            r=np.abs(np.load(base)["pairs"][-1]-val)
            print("check",idx,factor,np.max(r),flush=True)
            assert np.isfinite(val).all() and np.max(r)<.008
            np.savez(file,values=val,factor=factor,index=idx)
