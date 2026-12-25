"""Auxiliary 3D Boussinesq integrator with unobserved transverse velocity.

Free slip plates, fixed temperature, horizontally periodic. Integrate
temperature perturbations off the conductive state in free-fall units.
Extend even (horizontal velocity) and odd (vertical velocity, temperature)
fields across both plates and apply a solenoidal Fourier projection.
This is a small training simulator with artificial high-mode damping.
The synthetic free slip condition differs from the no-slip control.
"""
import math
import numpy as np
import torch
from continuum25 import intake as I
from escape30 import curriculum,rollout


class Cell:
    def __init__(self,b,device,seed,side=24,h=18):
        self.n,self.m,self.b=side,h,b
        self.device=device
        self.g=torch.Generator(device=device).manual_seed(int(seed))
        t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
        self.psi=t(rollout.binning(side))
        self.zeta=t(rollout.binning(h))
        self.S=t(np.fft.fftfreq(side,1./side))
        self.H=t(np.arange(h+1))
        self.z=t((np.arange(h)+.5)/h)
        self.reflect=torch.as_tensor((-np.arange(side))%side,device=device)
        self.mirror=torch.as_tensor((-np.arange(2*h))%(2*h),device=device)
        self.sign=t([1.,1.,-1.,-1.])[None,:,None,None,None]
        self.grids=(side,side,2*h)
        k,j,l=torch.meshgrid(self.S,self.S,self.H,indexing="ij")
        self.coords=torch.stack((k,j,l),0)[None]
        ratio=self.coords.abs()/t([side,side,2*h])[None,:,None,None,None]
        self.filter=(3.*ratio.amax(1,keepdim=True)<1.).float()
        self.filter[...,0,0,0]=0.
        self.damp=(3.*ratio).pow(8).sum(1,keepdim=True)
        self.time=t(np.zeros((b,1,1,1,1)))
        self.beta=torch.ones_like(self.time)
        self.q=torch.zeros((b,4,side,side,h+1),device=device,dtype=torch.complex64)
        self.reset()
        self.step=self.trace()

    def draw(self,a,c):
        return a+(c-a)*torch.rand((self.b,1,1,1,1),device=self.device,generator=self.g)

    def assign(self,key,value):
        if not hasattr(self,key):setattr(self,key,value.contiguous())
        else:getattr(self,key).copy_(value)

    def project(self,v):
        return v-self.lapinv*self.k*(self.k*v).sum(1,keepdim=True)

    def evenodd(self,a):
        other=a.index_select(2,self.reflect).index_select(3,self.reflect)
        return .5*(a+self.sign*other.conj())

    def reset(self):
        lx=self.draw(1.38,4.6)
        ly=lx*self.draw(.75,1.23)
        lz=lx*0.+2.
        k=self.coords*(math.tau/torch.cat((lx,ly,lz),1))
        d=(k*k).sum(1,keepdim=True)
        self.assign("k",k)
        self.assign("lapinv",d.clamp_min(.1).reciprocal())
        pr=self.draw(-.7,.45).exp()
        diffusivity=(pr*self.draw(4.65,6.7).mul(math.log(10.)).exp()).rsqrt()
        nu=pr*diffusivity
        self.assign("diss",d*torch.cat((nu.expand(-1,3,-1,-1,-1),diffusivity),1)+self.damp*self.draw(.86,3.6))
        self.time.copy_(self.draw(.013,.022)*torch.minimum(lx,ly).clamp(.8,1.3))
        self.beta.fill_(1.)
        x=torch.randn((self.b,4,*self.grids),device=self.device,generator=self.g)
        a=self.forward(x)*self.filter*(1.+.065*d).pow(-self.draw(.72,1.74))
        a=self.evenodd(a)
        v=self.project(a[:,:3])
        a=torch.cat([v,a[:,3:]],1)
        x=self.real(a)
        u=x[:,:3]
        u=u*self.draw(.012,.127)/(u.square().mean((1,2,3,4),keepdim=True)+1.e-12).sqrt()
        t=x[:,3:]
        t=t*self.draw(.015,.136)/(t.square().mean((1,2,3,4),keepdim=True)+1.e-12).sqrt()
        b=torch.arange(2*self.m,device=self.device)/self.m
        z=.5-(b-1.).abs()
        z=z*torch.sign((1.-b))
        z[0]=0.
        t=t+z*self.draw(.08,.96)
        self.q.copy_(self.evenodd(self.forward(torch.cat((u,t),1))*self.filter))

    def forward(self,v):
        return torch.fft.rfftn(v,dim=(-3,-2,-1))

    def real(self,z):
        return torch.fft.irfftn(z,s=self.grids,dim=(-3,-2,-1))

    def rhs(self,z):
        # Curl in spectral coordinates. Use the rotational form so
        # constant density forces can be eliminated in the projection.
        v,t=z[:,:3],z[:,3:]
        w=1j*torch.linalg.cross(self.k.to(z.dtype),v,dim=1)
        packed=self.real(torch.cat((z,w),1))
        flow=packed[:,:3]
        turn=torch.linalg.cross(flow,packed[:,4:],dim=1)
        adv=self.forward(torch.cat((turn,flow*packed[:,3:4]),1))
        accel=torch.cat((adv[:,:2],adv[:,2:3]+t),1)
        heat=v[:,2:3]-1j*(self.k*adv[:,3:]).sum(1,keepdim=True)
        return torch.cat((self.project(accel),heat),1)*self.filter

    def update(self):
        dt=self.time
        damp=(-.5*dt*self.beta*self.diss).exp()*self.filter
        a=self.q*damp
        b=a+dt*self.rhs(a)
        c=.5*(a+b+dt*self.rhs(b))*damp
        self.q.copy_(self.evenodd(c))

    def trace(self):
        if self.q.device.type!="cuda":return self.update
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):self.update()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):self.update()
        return graph.replay

    def observe(self,rows,sides,levels,vertical):
        v=self.real(self.q[:,3:])[:,0,:,:,:self.m+1]
        T=.5*(v[:,:,:,1:]+v[:,:,:,:-1])+1.-self.z
        up=T[rows,sides]
        hor=.5*(T[rows,:,:,levels]+T[rows,:,:,levels+1])
        return torch.where(vertical,self.psi@up@self.zeta.T,self.psi@hor@self.psi.T)

    def read(self,mode,warm,steps):
        self.reset()
        i,j,t=torch.as_tensor(I.sites()[I.arrays()[mode]],device=self.device).T.long()
        for _ in range(warm):self.step()
        past=self.q.clone()
        rows=torch.arange(self.b,device=self.device)
        sides=self.draw(0,self.n).long().flatten()
        levels=self.draw(.23*self.m,.73*self.m).long().flatten()
        vertical=self.draw(0.,1.).reshape(-1,1,1)>.5
        c=self.time.clone()*self.draw(.43,.82)
        beta=self.draw(.02,.27)
        speed=self.draw(.04,.21)
        values=[]
        for s in (-1.,1.):
            for d in (-1.,1.):
                self.time.copy_(c*(1.+d*speed))
                self.beta.copy_(1.+s*beta)
                self.q.copy_(past)
                frames=[self.observe(rows,sides,levels,vertical)]
                for _ in range(6):
                    for _ in range(steps):self.step()
                    frames.append(self.observe(rows,sides,levels,vertical))
                f=torch.stack(frames,1)
                x=f[:,4+t,i,j]
                y=torch.diff(f[:,2:,8:12,5:15],dim=1).flatten(1)
                values.append(torch.cat((x,y),1))
        ans=torch.stack(values,1)
        assert torch.isfinite(ans).all() and ans.abs().max()<4.
        return ans,vertical.flatten()


@torch.no_grad()
def generate(mode,n,device,seed,batch=96,side=24,h=18,labels=False,short=False):
    assert n%batch==0
    with curriculum.exact():
        cell=Cell(batch,device,seed,side,h)
        out=[]
        for j in range(n//batch):
            args=(100,7) if short else ((64,142,267,393)[(j*3)%4],(3,12,6,23,14,29)[j%6])
            out.append(cell.read(mode,*args))
        fields,orient=map(torch.cat,zip(*out))
    return (fields,orient) if labels else fields
