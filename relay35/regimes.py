"""Supplementary analytic random fields with varying space-time resolution.

All draws are independent of the evaluation archives. The latent travel
rate is retained for a diagnostic, never provided in a training tuple.
Four clock / spatial-width combinations use one common underlying field.
"""
import math
import numpy as np
import torch
from inverse29.generators import Draw
from relay34.material import save,MODE
from escape30 import curriculum
from . import source

LABELS=("Pulse","Plume")
SHIFTS=6


class Draws(Draw):
    def coordinates(self,n):
        dt=(self.span(n,-.72,.62)+self.steps*self.span(n,.10,.49)).exp()
        dx=(self.span(n,-.55,.54)+self.types*self.span(n,.08,.42)).exp()
        return dt,dx,self.x*dx,self.y*dx,self.t*dt

    def pulse(self,n,shift):
        u=self.span
        dt,dx,x,y,t=self.coordinates(n)
        speed=u(n,.81,1.2)
        freq=u(n,1.,2.95)
        offset=u(n,-4.3,5.8)
        # A fractional-delay finite-width pulse, plus a dispersed
        # monopole tail. Width and spacing in arbitrary physical units.
        early=self.unit(n)<.52
        diffuse=self.unit(n)<.39
        if shift==1:early=early|True
        if shift==2:diffuse=diffuse|True
        if shift==3:dt=dt*.48;t=t*.48
        if shift==4:dx=dx*.55;x=x*.55;y=y*.55
        if shift==5:freq=freq*1.38
        tilt=u(n,-.82,1.2)
        ringing=u(n,.6,1.35)
        z=0.
        for i in range(18):
            az=u(n,-math.pi,math.pi)
            up=u(n,-1.,1.)
            d=(1.-up.square()).sqrt()
            radius=u(n,2.5,5.85).exp()
            a=d*torch.cos(az)
            b=d*torch.sin(az)
            if i==0:
                vx=a
                vy=b
            squared=radius.square()+x.square()+y.square()-2.*radius*(x*a+y*b)
            r=squared.clamp_min(.5).sqrt()
            lag=(r-radius)/speed
            extra=torch.where(early,u(n,.22,4.)+i*.82,u(n,-7.,6.)) if i else 0.
            tau=t-lag-offset-extra
            w=freq/math.pi
            def taper(s):
                q=s.clamp(-3.,3.)
                return torch.sinc(q)*(.5+.5*torch.cos(math.pi/3.*q))
            h=taper(w*tau)
            h=h+tilt*taper(w*tau-ringing)
            amp=self.normal(n)*torch.where(diffuse,1.,.56*math.exp(-i*.132)) if i else 1.
            z=z+amp*h*(radius/r).clamp_max(2.)
        amp=u(n,-5.3,-1.52).exp()
        corr=self.observe(z,amp,0.,u(n,-10.,-3.).exp())
        rate=speed*dt/dx
        return corr,torch.cat([rate,vx*rate,vy*rate,freq*dt],-1)

    def plume(self,n,shift):
        # Plane-wave solution of advection-diffusion on R^3.
        # Superpose a static measurement gradient on the section.
        dt,dx,x,y,t=self.coordinates(n)
        u=self.span
        az=u(n,-math.pi,math.pi)
        v=u(n,-3.45,.62).exp()
        vx,vy=v*az.cos(),v*az.sin()
        vz=u(n,-1.12,1.12)*v
        length=u(n,-1.51,1.03).exp()
        diff=u(n,-6.,-2.65).exp()
        strat=self.unit(n)<.46
        if shift==1:vz=vz*0.
        if shift==2:vz=vz*4.4
        if shift==3:dt=dt*3.8;t=t*3.8
        if shift==4:dx=dx*.44;x=x*.44;y=y*.44
        if shift==5:strat=strat&False
        tilt=u(n,.06,.98)
        base=u(n,.08,.92)
        amp=u(n,-4.,-1.84).exp()
        fluct=0.
        for i in range(24):
            k=length*u(n,.45,2.13)
            angle=u(n,-math.pi,math.pi)
            a=k*angle.cos()
            b=k*angle.sin()*torch.where(strat,tilt,1.)
            c=k*u(n,-1.,1.)
            w=a*vx+b*vy+c*vz
            rate=diff*(a.square()+b.square()+c.square())
            # Common initial time for the two clocks.
            elapsed=t+4.*dt.amax(1,keepdim=True)
            phase=a*x+b*y-t*w+u(n,-math.pi,math.pi)
            fluct=fluct+self.normal(n)*phase.cos()*(-elapsed*rate).exp()
        slope=torch.where(strat,u(n,-.085,-.028),0.)
        z=fluct/math.sqrt(12.)+y*slope/amp
        corr=self.observe(z,amp,base,u(n,-12.,-4.7).exp())
        return corr,torch.cat([v*dt/dx,vx*dt/dx,vy*dt/dx,vz*dt/dx],-1)


@torch.no_grad()
def generate(folder,split="Study",device="cuda",batches=None,batch=384):
    assert split in ("Study","Cal","Check")
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True,parents=True)
    idx=("Study","Cal","Check").index(split)
    if batches is None:batches=(96,6,12)[idx]
    assert batches%SHIFTS==0
    for j,key in enumerate(LABELS):
        file=folder/(key+split+".npz")
        if file.exists():continue
        seed=3579901+idx*100003+j*101
        a=Draws(MODE,device,seed)
        rows=[]
        rates=[]
        with curriculum.exact():
            f=a.pulse if j==0 else a.plume
            for i in range(batches):
                v,r=f(batch,i%SHIFTS)
                assert v.shape==(batch,4,235) and r.shape==(batch,4,4)
                assert torch.isfinite(v).all()and torch.isfinite(r).all()
                rows.append(v.cpu().numpy())
                rates.append(r.cpu().numpy())
        save(file,np.concatenate(rows),seed=seed,rates=np.concatenate(rates),
             shift=np.repeat(np.arange(batches)%SHIFTS,batch))
        print("generated",key,split,batch*batches,flush=True)


def make(new,folder,root,older,device="cuda"):
    bank=source.make(new,folder,root,older,device)
    for j,k in enumerate(LABELS,1):
        with np.load(new/(k+"Study.npz"))as z:
            v=torch.as_tensor(z["values"],device=device)
        w=torch.cat((bank[j],v))
        gen=torch.Generator(device="cpu").manual_seed(3551751+j)
        bank[j]=w.index_select(0,torch.randperm(len(w),generator=gen).to(device))
    assert [len(w)for w in bank]==[118784,135168,141312]
    return bank


def tests(new,split):
    assert split in ("Cal","Check")
    for name in LABELS:
        with np.load(new/(name+split+".npz"))as z:
            for j in range(SHIFTS):
                k=z["shift"]==j
                v=z["values"][k].reshape(-1,235)
                yield name+str(j),(v[:,:75],v[:,75:]),np.repeat(np.arange(k.sum()),4)
