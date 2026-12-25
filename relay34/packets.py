"""Random incident wave packets and disturbed scalar fronts.

A source is not a recorded room. Time is reported in sampling intervals
and distance in cells. Source families are never given to a regressor.
"""
import math
import numpy as np
import torch
from inverse29.generators import Draw
from escape30 import curriculum
from .material import save,MODE


class Generator(Draw):
    def path(self,n):
        # Far and near scatterers. All offsets denote propagation
        # relative to the center. Four timescales on a shared geometry.
        q=self.span
        c=q(n,.44,1.65)
        amp=q(n,.045,.24)
        trail=self.unit(n)<.62
        width=q(n,.48,1.53)
        delay=q(n,-4.,4.)*torch.where(trail,3.,1.)
        d=q(n,.003,.17)
        expansion=1.+self.steps*q(n,.045,.32)
        scale=1.+self.types*q(n,.07,.31)
        z=0.
        for j in range(14):
            dep=q(n,6.,95.)
            theta=q(n,-math.pi,math.pi)
            alpha=q(n,-.9,.9)
            m=(1.-alpha.square()).sqrt()
            u=dep*m*torch.cos(theta)
            v=dep*m*torch.sin(theta)
            r=torch.sqrt((self.x-u).square()+(self.y-v).square()+(dep*alpha).square()+.1)
            dt=(r-dep)/c
            strength=1. if j==0 else q(n,-1.,1.)*torch.exp(-d*j)
            if j:
                length=q(n,-15.,6.) if j<9 else q(n,-30.,-2.)
                dt=dt-length
                strength=strength*torch.where(trail,.87,.37)
            # Modulated sinc packets include both signs and
            # a short negative pressure tail. Vary the aperture
            # bandwidth independently of the clock.
            t0=q(n,-1.,1.)*width
            x=(self.t*expansion-dt-delay-t0)/(width*scale)
            h=q(n,.15,.98)
            y=torch.sinc(x*.62)-h*torch.sinc((x-1.4)*.6)
            z=z+strength*(dep/r.clamp_min(1.)).clamp_max(2.7)*y/(1.+.01*x.square())
        return self.observe(z,amp,0.,q(n,-8.3,-3.7).exp())

    def eddy(self,n):
        # Smooth sheets and small eddies can traverse a slice with
        # or without a resolved in-plane transport direction.
        q=self.span
        theta=q(n,-math.pi,math.pi)
        speed=q(n,.08,1.76)
        vx=speed*torch.cos(theta)
        vy=speed*torch.sin(theta)
        length=q(n,2.45,13.)
        slope=q(n,-.038,.038)
        line=q(n,-2.,2.)
        gamma=q(n,.01,.40)
        pulse=q(n,.01,.9)
        h=self.t*(1.+self.steps*q(n,.15,.54))
        scale=length*(1.+self.types*q(n,.12,.45))
        x0=self.x-h*vx
        y0=self.y-h*vy
        x=x0+line*torch.sin(.32*y0+q(n,-3.,3.))+y0*h*slope
        y=y0+line*torch.cos(.34*x0+q(n,-3.,3.))-x0*h*slope
        z=0.
        for j in range(18):
            angle=q(n,-math.pi,math.pi)
            r=q(n,.35,2.65)*(1.+j/7.)
            k=(r/scale).clamp(.04,3.)
            a=k*(x*torch.cos(angle)+y*torch.sin(angle))
            b=gamma*q(n,-1.,1.)*h*r
            z=z+torch.cos(a+b+q(n,-math.pi,math.pi))*self.normal(n)/(1.+r)
        y=z+.35*pulse*torch.tanh(z*3.)
        return self.observe(y,q(n,.01,.18),q(n,-.46,.64),q(n,-9.,-3.7).exp())


def make(folder,split="Study",device="cuda",n=None):
    off=("Study","Cal","Check").index(split)
    n=n or (32768,2048,2048)[off]
    for j,k in enumerate(("path","eddy","periodic")):
        out=folder/(k+split+".npz")
        if out.exists():continue
        seed=34121171+100*j+off
        eng=Generator(MODE,device,seed)
        rows=[]
        with torch.no_grad(),curriculum.exact():
            for start in range(0,n,512):
                u=getattr(eng,k)(min(512,n-start))
                assert torch.isfinite(u).all()
                rows.append(u.cpu().numpy())
        save(out,np.concatenate(rows),seed=seed)
        print(k,split,n,flush=True)
