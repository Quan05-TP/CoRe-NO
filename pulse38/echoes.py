"""Room-scale pulse mixtures in dimensionless units, with no target archive.

The independent axes in a quartet are the sensor grid pitch and the
report period. The continuous pressure is measured through a compact
band-limited pulse approximation, or a mixture of delayed copies.
No measured room geometry or sensor data are used.
"""
import math
import torch
import numpy as np
from inverse29.generators import Draw
from frontier36 import risk


class Images(Draw):
    def draw(self,n,style):
        s=self.span
        # dx output spacing, dt report interval, sound speed one.
        spacing=s(n,-.39,.43).exp()*(1.+self.types*s(n,.05,.24))
        period=s(n,-.33,.65).exp()*(1.+self.steps*s(n,.12,.31))
        if style in (1,4):period=period*1.76
        if style==2:period=period*.84
        x=spacing*self.x
        y=spacing*self.y
        t=period*self.t
        # Band relative to travel time across a typical cell. Include
        # strongly undersampled and steep low-pass reports.
        band=s(n,.77,2.66)
        if style in (0,1,2):band=s(n,1.61,2.53)
        if style in (3,4):band=s(n,.67,1.57)
        full=style in (3,4,5)
        tilt=s(n,-.88,.36)
        high=s(n,-.65,.31)
        lag=s(n,.35,1.65)
        late=self.unit(n)<.5
        if style in (0,3):late=late&False
        if style in (2,5):late=late|True
        start=torch.where(late,s(n,-14.,-5.),s(n,-5.5,6.3))
        gap=s(n,.38,2.27)
        w=s(n,.18,1.37)
        az=s(n,0.,math.tau)
        pole=s(n,-1.,1.)
        if style==2:pole=.33*pole
        z=0.
        for j in range(22):
            angle=az if not j else s(n,0.,math.tau)
            normal=pole if not j else s(n,-1.,1.)
            proj=(1.-normal.square()).sqrt()
            radius=s(n,3.24,5.61).exp()
            # Scatter horizontally projected impulses about a dominant
            # arrival. The center delay is common to measurements and
            # forecast, including the first three previous times.
            dt=start if not j else torch.where(late,s(n,-12.,12.),
                    start+gap*(float(j)+s(n,-.42,.42)))
            dot=proj*(angle.cos()*x+angle.sin()*y)
            r=(radius.square()+x.square()+y.square()-2.*radius*dot).sqrt()
            advance=(2.*radius*dot-x.square()-y.square())/(radius+r)
            phase=band*(t-dt+advance)
            def packet(v):
                # Continuous sinc through a finite Hann aperture.
                u=v/math.pi
                a=(u/4.).clamp(-1.,1.)
                return torch.sinc(u)*(.5+.5*torch.cos(math.pi*a))
            f=packet(phase)
            if full:
                f=f+tilt*packet(phase-lag*math.pi)+high*packet(phase-2.*lag*math.pi)
            if j:
                coeff=self.normal(n)*torch.where(late,w,.59*w*math.exp(-.16*j))
            else:coeff=self.sign(n)
            z=z+coeff*f*radius/r
        # Instrument background chosen before sensor restriction.
        d=s(n,-8.1,-3.72).exp()
        amp=s(n,-4.45,-1.74).exp()
        q=z+(.12*d)*self.normal(n)
        return self.observe(q,amp,0.,d)


class Torus(Draw):
    """Cellular incompressible rolls. Snapshots composed from elementary volume-preserving maps
    in sheared and translating coordinates; imposed thermal layers
    are static and may be much larger than the fluctuating signal.
    """
    def draw(self,n,style):
        s=self.span
        dp=(s(n,-.47,.64)+self.types*s(n,.18,.45)).exp()
        dt=(s(n,-.6,.62)+self.steps*s(n,.18,.32)).exp()
        x,y,t=self.x*dp,self.y*dp,self.t*dt
        # Some cuts are almost parallel to a streamer and others
        # intercept sign changes across several rolls.
        a=s(n,-math.pi,math.pi)
        layered=style in (0,1,2)
        if layered:a=torch.where(self.unit(n)<.56,0.,math.pi*.5)+self.normal(n)*.06
        u=x*a.cos()+y*a.sin()
        v=y*a.cos()-x*a.sin()
        k=s(n,.14,.67)
        m=k*s(n,.4,1.25)
        r=s(n,-4.5,-.22).exp()
        jump=self.normal(n)*r
        h=s(n,.04,1.24)
        p=s(n,0.,math.tau)
        b=s(n,0.,math.tau)
        c=s(n,0.,math.tau)
        g=s(n,-.43,.65)
        # Analytic shear map, followed by a constant translation.
        # Several scales pass through the same characteristics.
        vx=r*(g+h*torch.sin(v*m+b))
        ux=u-t*vx
        vy=jump*(.3+.74*torch.sin(ux*k+p))
        vz=v-t*vy
        q=torch.zeros((n,4,395),device=self.device)
        for j in range(1,8):
            speed=s(n,-.33,.43)
            side=s(n,.4,1.72)
            if style==2:side*=.41
            arg=k*(ux+speed*r*t)*j+p*j
            cell=torch.sin(arg)*torch.sin(vz*m*side+c)
            if style in (0,2,4):
                cell=torch.tanh(cell*s(n,.9,5.4))
            if j>1:cell=cell*self.normal(n)*(.48/j**1.22)
            q=q+cell
        if style==5:
            # A different smooth field in a thin moving layer.
            width=s(n,.3,2.3)
            q=q*torch.sigmoid(((v-jump*t).abs()-s(n,2.,7.))/width)
        if layered:
            steep=s(n,.9,8.8)
            profile=torch.tanh((v+s(n,-4.,4.))/steep)
            q=q*s(n,.15,.86)+profile
        noise=s(n,-11.,-4.8).exp()
        return self.observe(q,s(n,-3.65,-1.61).exp(),s(n,.0,.83),noise)


def simulate(which,role,device="cuda",batches=None,batch=192):
    from escape30 import curriculum
    j=("Images","Torus").index(which)
    part=("Study","Law","Tune","Verify","Check").index(role)
    sim=(Images,Torus)[j](risk.MODE,device,3810921+10357*j+2911*part)
    if batches is None:batches=288 if role=="Study" else 6
    assert batches%6==0 and batch>0
    results=[]
    with torch.no_grad(),curriculum.exact():
        for i in range(batches):
            v=sim.draw(batch,i%6)
            results.append(v)
        z=torch.cat(results)
        assert torch.isfinite(z).all() and z.shape==(batch*batches,4,235)
    return z


def tests(device="cpu",batches=6,batch=128):
    for label in ("Images","Torus"):
        src=simulate(label,"Check",device,batches,batch).cpu().numpy().reshape(-1,6,batch,4,235)
        for j in range(6):
            z=src[:,j].reshape(-1,235)
            yield label+str(j),(z[:,:75],z[:,75:]),np.arange(len(z))//4
