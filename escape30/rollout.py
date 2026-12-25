"""Coupled training examples with a physical clock outside the input.

Integrate random Boussinesq flows in a periodic horizontal direction
with projected wall velocity, a fixed vertical temperature difference,
and a dealiased Fourier truncation. Vary aspect, dissipation and scale.
Extract exactly the same locations as in the source bank. Four forward
resolutions per start (two time steps crossed with two diffusivities).
No test measurements or physical parameters are needed here.
"""
import numpy as np
import torch
from continuum25 import intake as I
from . import scenes


def binning(n):
    i=np.arange(n)
    b=np.arange(20)[:,None]*n/20.
    return (np.minimum(i+1,b+n/20.)-np.maximum(i,b)).clip(0.)/(n/20.)


class Fluid:
    def __init__(self,b,device,seed,n=64,m=48):
        self.n,self.m=n,m
        self.batch=b
        self.rng=torch.Generator(device=device).manual_seed(int(seed))
        self.device=device
        def ten(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
        self.xmat=ten(binning(n))
        self.zmat=ten(binning(m//2)).T.contiguous()
        self.z=ten((np.arange(m//2)+.5)/(m//2))
        self.odd=torch.as_tensor((-np.arange(n))%n,device=device)
        self.ix=ten(np.fft.fftfreq(n,1./n)[:,None])
        self.iz=ten(np.fft.rfftfreq(m,1./m)[None])
        self.keep=((self.ix.abs()<n/3.)&(self.iz>0.)&(self.iz<m/3.)).float()
        self.high=((self.ix*3/n)**2+(self.iz*3/m)**2)**4
        self.time=torch.zeros((b,1,1,1),device=device)
        self.q=torch.zeros((b,2,n,m//2+1),device=device,dtype=torch.complex64)
        self.mask=torch.empty((b,2,n,m//2+1),device=device)
        self.vel=torch.empty_like(self.q)
        self.source=torch.empty_like(self.q)
        self.dh=torch.empty_like(self.q[:,:1])
        self.dv=(1j*np.pi*self.iz*self.keep)[None,None]
        self.trace=torch.empty((b,n,m//2+1,2),device=device)
        self.lift=torch.empty_like(self.trace)
        self.reset()

    def sample(self,lo=0.,hi=1.):
        return lo+(hi-lo)*torch.rand((self.batch,1,1),device=self.device,generator=self.rng)

    def reset(self):
        b,n,m=self.batch,self.n,self.m
        # Broad random scales with a higher mass at long horizontal boxes.
        aspect=self.sample(1.2,4.4)
        aspect=torch.where(self.sample()<.4,self.sample(3.8,4.1),aspect)
        h=self.ix*(2.*np.pi/aspect)
        v=np.pi*self.iz
        d2=(h*h+v*v).clamp_min(1.e-12)
        self.dh[:,0]=1j*h*self.keep
        self.vel[:,0]=self.dv[0,0]/d2
        self.vel[:,1]=-self.dh[:,0]/d2
        self.source[:,0]=self.dh[:,0]
        self.source[:,1]=self.vel[:,1]
        base=v*self.keep
        u=torch.stack((base*(self.iz.remainder(2)==0),base*(self.iz.remainder(2)==1)),-1)
        self.trace.copy_(self.vel[:,0].imag[...,None]*(u!=0.))
        self.lift.copy_(u/(self.trace*u).sum(2,keepdim=True).clamp_min(1.e-10))
        ra=self.sample(5.22,7.2).mul(np.log(10.)).exp()
        pr=self.sample(-.32,.43).exp()
        kappa=(ra*pr).rsqrt()
        self.diff=torch.stack((pr*kappa,kappa),1)*d2[:,None]
        self.visc=self.sample(.28,.85)[:,None]*self.high
        self.dt=(.012*torch.minimum(aspect/2.,torch.ones_like(aspect)))[:,None]
        x=torch.randn(b,n,m,device=self.device,generator=self.rng)
        theta=torch.fft.rfft2(.5*(x-x.index_select(2,(-torch.arange(m,device=self.device))%m)))
        r2=1.+(self.ix*self.sample(.55,1.6))**2+(self.iz*self.sample(.7,2.1))**2
        shape=self.keep*r2.pow(-self.sample(.49,1.28))
        theta=theta*shape
        scale=torch.fft.irfft2(theta).square().mean((1,2),keepdim=True).clamp_min(1.e-10).rsqrt()
        theta=theta*(self.sample(.03,.165)*scale)
        bg=torch.zeros((b,n,m),device=self.device)
        z=torch.arange(1,m//2,device=self.device)/(m//2.)
        bg[:,:,1:m//2]=self.sample(.07,.99)*(z-.5)+self.sample(-.12,.12)
        bg[:,:,m//2+1:]=-bg[:,:,1:m//2].flip(2)
        self.q.zero_()
        self.q[:,1]=theta+torch.fft.rfft2(bg)*self.keep
        self.install(self.dt,1.)

    def install(self,dt,beta):
        self.time.copy_(dt)
        self.mask.copy_((-.5*dt*(beta*self.diff+self.visc)).exp()*self.keep)

    def rhs(self,u):
        h,v,w,a=torch.fft.irfft2(torch.cat((u[:,:1]*self.vel,u),1)).unbind(1)
        flux=torch.fft.rfft2(torch.stack([h*w,h*a,v*w,v*a],1))
        return u.flip(1)*self.source-flux[:,:2]*self.dh-flux[:,2:]*self.dv

    def step(self):
        dt=self.time
        a=self.q*self.mask
        b=a+dt*self.rhs(a)
        c=.75*a+.25*(b+dt*self.rhs(b))
        v=(a+2.*(c+dt*self.rhs(c)))*(1./3.)*self.mask
        v=.5*(v-v.index_select(2,self.odd).conj())
        w=v[:,0]
        for i in (0,1):
            w.sub_((w*self.trace[...,i]).sum(2,keepdim=True)*self.lift[...,i])
        self.q.copy_(v)

    def field(self):
        a=torch.fft.irfft2(self.q[:,1])
        z=a[:,:,:self.m//2]+a[:,:,1:self.m//2+1]
        return self.xmat@(.5*z+(1.-self.z))@self.zmat

    def advance(self):
        if self.q.device.type!="cuda":return self.step
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        old=self.q.clone()
        with torch.cuda.stream(s):
            for _ in range(4):self.step()
        torch.cuda.current_stream().wait_stream(s)
        self.q.copy_(old)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=s):
            self.step()
        self.q.copy_(old)
        return graph.replay

    def read(self,advance,mode,warm=560,sub=3):
        self.reset()
        index=torch.as_tensor(I.sites()[I.arrays()[mode]],device=self.device)
        i,j,k=index.T.long()
        for _ in range(warm):
            advance()
        start=self.q.clone()
        dt=self.dt*self.sample(-3.2,-.29)[:,None].exp()
        gain=self.sample(.025,.22)[:,None]
        rate=self.sample(.025,.23)[:,None]
        rows=[]
        for s in (-1.,1.):
            for t in (-1.,1.):
                self.install(dt*(1.+t*rate),1.+s*gain)
                self.q.copy_(start)
                a=[self.field()]
                for _ in range(6):
                    for _ in range(sub):advance()
                    a.append(self.field())
                a=torch.stack(a,1)
                x=a[:,4+k,i,j]
                y=torch.diff(a[:,2:,8:12,5:15],dim=1).flatten(1)
                rows.append(torch.cat([x,y],1))
        z=torch.stack(rows,1)
        assert z.shape==(self.batch,4,235)
        assert torch.isfinite(z).all() and z.abs().max()<4.
        return z


@torch.no_grad()
def generate(mode,n,device,seed,batch=256):
    assert n%batch==0
    state=Fluid(batch,device,seed)
    advance=state.advance()
    z=[]
    for j in range(n//batch):
        b=state.read(advance,mode,(144,368,640,960)[j%4])
        z.append(b)
    return torch.cat(z)
