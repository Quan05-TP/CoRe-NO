"""Portable 2D conjugate heat transfer, adapted from the project's FV solver.

Boussinesq projection, limited finite-volume advection and SSPRK2. Solid
temperature remains coupled through face conductivities. Volumetric powers
are held constant over each command interval. All integration is float64.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F


def nface(x,low):
    return F.pad(x,(0,0,0,0,1,0) if low else (0,0,0,0,0,1))


class FV:
    def faces(self,q):
        u,v,w=q[:,1:2],q[:,2:3],q[:,3:4]
        return (u+u.roll(-1,-1))*.5,(v+v.roll(-1,-2))*.5,(w[:,:,1:]+w[:,:,:-1])*.5

    def gradients(self,face):
        e,n,t=face
        div=(e-e.roll(1,-1))/self.dx+(n-n.roll(1,-2))/self.dy+(nface(t,False)-nface(t,True))/self.dz
        rhs=torch.einsum("ij,bcjyx->bciyx",self.dct,div)
        p=torch.fft.irfft2(torch.fft.rfft2(rhs)*self.inv,s=rhs.shape[-2:])
        p=torch.einsum("ji,bcjyx->bciyx",self.dct,p)
        return (p.roll(-1,-1)-p)/self.dx,(p.roll(-1,-2)-p)/self.dy,(p[:,:,1:]-p[:,:,:-1])/self.dz

    @staticmethod
    def slope(lo,hi):
        mag=torch.minimum(.5*(lo+hi).abs(),2*torch.minimum(lo.abs(),hi.abs()))
        return torch.where(lo*hi>0,lo.sign()*mag,0.)

    def face_project(self,q):
        faces=self.faces(q);grad=self.gradients(faces)
        return [x-g for x,g in zip(faces,grad)]

    def velocity_project(self,q):
        gx,gy,gz=self.gradients(self.faces(q))
        return torch.cat((q[:,:1],q[:,1:2]-.5*(gx+gx.roll(1,-1)),q[:,2:3]-.5*(gy+gy.roll(1,-2)),
                          q[:,3:4]-.5*(nface(gz,True)+nface(gz,False))),1)

    def rhs(self,q,wall):
        e,n,t=self.face_project(q)
        sx=self.slope(q-q.roll(1,-1),q.roll(-1,-1)-q)
        sy=self.slope(q-q.roll(1,-2),q.roll(-1,-2)-q)
        dz=q[:,:,1:]-q[:,:,:-1];sz=self.slope(nface(dz,True),nface(dz,False))
        fx=e*torch.where(e>=0,q+sx*.5,(q-sx*.5).roll(-1,-1))
        fy=n*torch.where(n>=0,q+sy*.5,(q-sy*.5).roll(-1,-2))
        fz=t*torch.where(t>=0,(q+sz*.5)[:,:,:-1],(q-sz*.5)[:,:,1:])
        adv=-((fx-fx.roll(1,-1))/self.dx+(fy-fy.roll(1,-2))/self.dy+(nface(fz,False)-nface(fz,True))/self.dz)
        ext=F.pad(q,(0,0,0,0,1,1),mode="replicate")
        lap=(q.roll(1,-1)+q.roll(-1,-1)-2*q)/self.dx**2+(q.roll(1,-2)+q.roll(-1,-2)-2*q)/self.dy**2
        lap=lap+(ext[:,:,2:]+ext[:,:,:-2]-2*q)/self.dz**2
        wallterm=torch.zeros_like(q)
        low=torch.zeros_like(q[:,:,0]);low[:,:1]=wall
        wallterm[:,:,0]=2*(low-q[:,:,0])/self.dz**2
        wallterm[:,:,-1]=-2*q[:,:,-1]/self.dz**2
        force=torch.zeros_like(q);force[:,3:4]=q[:,:1]
        return adv+self.diff*(lap+wallterm)+force,self.kappa*wallterm[:,:1].mean((-3,-2,-1))

class Coupled:
    def __init__(self, fluid_height, ra, wall_k, wall_c, device):
        self.h = h = fluid_height
        self.width = w = 2*h
        self.depth = d = 1
        self.plate = h//8
        self.example = torch.zeros(1,4,h,d,w,device=device,dtype=torch.float64)
        self.flow = f = FV()
        f.dx = 2./w
        f.dy = 2.
        self.dz = f.dz = 1./h
        self.dx, self.dy = f.dx, f.dy
        f.nu = f.kappa = self.kappa = 1./math.sqrt(ra)
        f.diff = self.example.new_tensor([f.kappa,f.nu,f.nu,f.nu]).view(1,4,1,1,1)
        kz=torch.arange(h,device=device,dtype=torch.float64)
        ky=torch.fft.fftfreq(d,device=device,dtype=torch.float64)*d
        kx=torch.fft.rfftfreq(w,device=device,dtype=torch.float64)*w
        eig=-4*((torch.sin(math.pi*kz/(2*h))/f.dz)[:,None,None].square()
                +(torch.sin(math.pi*ky/d)/f.dy)[None,:,None].square()
                +(torch.sin(math.pi*kx/w)/f.dx)[None,None,:].square())
        f.inv=eig.reciprocal()
        f.inv[0,0,0]=0.
        # The orthonormal Neumann basis is built in FP64 for the global audit.
        cs=torch.cos(math.pi/h*kz[:,None]*(kz[None,:]+.5))*math.sqrt(2/h)
        cs[0]/=math.sqrt(2.)
        f.dct=cs
        p=self.plate
        self.region=slice(p,p+h)
        self.k=self.example.new_ones(1,1,h+2*p,1,1)*f.kappa
        self.cap=torch.ones_like(self.k)
        self.k[:,:,:p]*=wall_k[0]
        self.k[:,:,p+h:]*=wall_k[1]
        self.cap[:,:,:p]*=wall_c[0]
        self.cap[:,:,p+h:]*=wall_c[1]
        self.kface=2*self.k[:,:,:-1]*self.k[:,:,1:]/(self.k[:,:,:-1]+self.k[:,:,1:])
        self.resistance=float((1./self.k).sum()/h)
        self.conductive=1./self.resistance
        self.diffusion=2*max(f.nu,float((self.k/self.cap).max()))*(self.dx**-2+self.dz**-2+(self.dy**-2 if d>1 else 0.))

        # Eight independently controlled strips per solid. Heat deposition
        # spans the solid band adjacent to the fluid, of physical thickness 1/32.
        self.band = h//32
        self.low = slice(p-self.band, p)
        self.high = slice(p+h, p+h+self.band)
        self.heat = torch.zeros_like(self.k).expand(1,1,h+2*p,1,w).clone()
        self.injection = self.k.new_zeros(())

    def set_drive(self, power):
        if power.shape != (2,8):
            raise ValueError("power requires eight strip intensities per plate")
        q=self.k.new_tensor(power).repeat_interleave(self.width//8,dim=-1)
        self.heat[:,:,self.low]=q[0]
        self.heat[:,:,self.high]=q[1]
        self.injection=self.heat.mean((-2,-1)).sum()*self.dz

    def solid_observations(self,temp):
        # Fixed physical footprint at every grid resolution.
        out=[]
        for layer in (self.low,self.high):
            strip=temp[:,:,layer].mean((0,1,2,3)).reshape(8,-1).mean(-1)
            out.append(strip)
        return torch.cat(out)

    def initial(self,seed,perturb=True):
        h,w,d,p=self.h,self.width,self.depth,self.plate
        z=(torch.arange(h,device=self.k.device,dtype=self.k.dtype)+.5).view(-1,1,1)/h
        x=(torch.arange(w,device=self.k.device,dtype=self.k.dtype)+.5).view(1,1,-1)*self.dx
        y=(torch.arange(d,device=self.k.device,dtype=self.k.dtype)+.5).view(1,-1,1)*self.dy
        rng=np.random.default_rng(seed)
        r=1./(h*self.k)
        t=(1.-self.conductive*(r.cumsum(2)-.5*r)).expand(1,1,-1,d,w).clone()
        vel=self.example[:,1:].clone()
        if perturb:
            for ix in range(1,4):
                kx=ix*math.pi
                ky=(4-ix)*math.pi if d>1 else 0.
                phase=kx*x+ky*y+float(rng.uniform(0,2*math.pi))
                amp=.045*rng.uniform(.7,1.)/(ix*math.sqrt(kx*kx+ky*ky))
                vel[:,0]+=amp*kx*math.pi*torch.sin(2*math.pi*z)*torch.cos(phase)
                vel[:,1]+=amp*ky*math.pi*torch.sin(2*math.pi*z)*torch.cos(phase)
                vel[:,2]+=amp*(kx*kx+ky*ky)*torch.sin(math.pi*z).square()*torch.sin(phase)
                t[:,:,self.region]+=.012/ix*torch.sin(math.pi*z).square()*torch.cos(phase+float(rng.random()))
        return t,vel

    def boundary(self,temp):
        return (2*self.k[:,:,0]*(1.-temp[:,:,0])/self.dz, 2*self.k[:,:,-1]*temp[:,:,-1]/self.dz)

    def rhs(self,temp,vel):
        sl=self.region
        theta=temp[:,:,sl]
        state=torch.cat((theta,vel),1)
        flow=self.flow
        zero=torch.zeros_like(theta[:,:,0])
        rhs,_=flow.rhs(state,zero)
        # A horizontally uniform buoyancy force is hydrostatic and absorbed in pressure.
        momentum=rhs[:,1:].clone()
        momentum[:,2]-=theta[:,0].mean((-2,-1),keepdim=True)
        east,north,top=flow.face_project(state)
        sx=flow.slope(theta-theta.roll(1,-1),theta.roll(-1,-1)-theta)
        sy=flow.slope(theta-theta.roll(1,-2),theta.roll(-1,-2)-theta)
        dv=theta[:,:,1:]-theta[:,:,:-1]
        sz=flow.slope(nface(dv,True),nface(dv,False))
        jx=-self.k*(temp.roll(-1,-1)-temp)/self.dx
        jy=-self.k*(temp.roll(-1,-2)-temp)/self.dy
        jz=-self.kface*(temp[:,:,1:]-temp[:,:,:-1])/self.dz
        jx[:,:,sl]+=east*torch.where(east>=0,theta+sx/2,(theta-sx/2).roll(-1,-1))
        jy[:,:,sl]+=north*torch.where(north>=0,theta+sy/2,(theta-sy/2).roll(-1,-2))
        jz[:,:,self.plate:self.plate+self.h-1]+=top*torch.where(top>=0,(theta+sz/2)[:,:,:-1],(theta-sz/2)[:,:,1:])
        hot,cold=self.boundary(temp)
        vertical=torch.cat((hot.unsqueeze(2),jz,cold.unsqueeze(2)),2)
        dt=-((jx-jx.roll(1,-1))/self.dx+(jy-jy.roll(1,-2))/self.dy+(vertical[:,:,1:]-vertical[:,:,:-1])/self.dz)/self.cap
        dt=dt+self.heat/self.cap
        return dt,momentum,(hot-cold).mean()+self.injection,vertical

    def project(self,temp,velocity):
        return self.flow.velocity_project(torch.cat((temp[:,:,self.region],velocity),1))[:,1:]

    def energy(self,temp):
        return (self.cap*temp).mean((-2,-1)).sum()*self.dz

    def step(self,temp,vel,interval):
        rem=interval
        maxres=0.; heat=0.; substeps=0
        net=self.k.new_zeros(self.h+2*self.plate+1)
        while rem > max(1e-13,interval*1e-12):
            speed=float((vel[:,0].abs()/self.dx+vel[:,1].abs()/self.dy+vel[:,2].abs()/self.dz).max())
            dt=min(rem,.45/(self.diffusion+speed))
            before=self.energy(temp)
            a,b,flux0,j0=self.rhs(temp,vel)
            tp=temp+dt*a
            vp=self.project(tp,vel+dt*b)
            da,db,flux1,j1=self.rhs(tp,vp)
            temp=.5*(temp+tp+dt*da)
            vel=.5*(vel+self.project(temp,vp+dt*db))
            flux=float(.5*dt*(flux0+flux1))
            maxres=max(maxres,abs(float(self.energy(temp)-before)-flux))
            net += .5*dt*(j0+j1).mean((0,1,3,4))
            heat+=flux
            substeps+=1
            rem-=dt
        return temp,vel,maxres,heat,substeps,net
