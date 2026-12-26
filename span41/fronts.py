"""Instrumented peaks, shoulders, spherical spreading and interference.

A windowed low-pass point-spread function has a steep time derivative.
Near an isolated arrival, both the amplitude and the estimated phase
are important. No room impulse response, time label or sensor metadata
is read. Jittered time scales and pitch are common to every reader.
"""
import math
import torch
from escape30 import curriculum
from inverse29.generators import Draw


class Source(Draw):
    def sample(self,n,style,near=True):
        s=self.span
        shift=s(n,-.12,.12)
        jitter=shift.exp() if style in (1,3,5) else 1.
        clock=(4.+self.steps)*jitter
        pitch=3.+self.types*s(n,.0,.39)
        if style in (0,2,4):
            pitch=torch.where(self.types<0.,3.,pitch)
        else:
            pitch=pitch*jitter
        x,y,t=self.x*pitch,self.y*pitch,self.t*clock
        offset=s(n,-.50,.50)
        if style in (0,1):
            center=s(n,-9.,9.)
        elif style==2:
            center=torch.where(self.unit(n)<.5,16. if near else -8.,4.)+offset
        elif style==3:
            center=s(n,-21.,21.)
        elif style==4:
            center=-8.+12.*(self.unit(n)*5.).floor()+offset
        else:
            center=s(n,-18.,27.)
        f=.22916666666666666
        band=s(n,.16,.29) if style in (1,3,5) else f
        width=s(n,9.,18.) if style in (1,3,5) else 12.
        def kernel(dt):
            z=(dt/width).clamp(-1.,1.)
            return torch.sinc(band*dt)*(.5+.5*torch.cos(math.pi*z))
        def burst(delay,distance,phi,z):
            gain=(1.-z.square()).clamp_min(0.).sqrt()
            dot=gain*(x*phi.cos()+y*phi.sin())
            r2=x.square()+y.square()
            r=(r2-2.*distance*dot+distance.square()).clamp_min(.25).sqrt()
            delta=(r2-2.*distance*dot)/(r+distance)
            return kernel(t-delay-delta)*(distance/r)
        phase=s(n,0.,math.tau)
        # Azimuth and elevation do not encode a receiver ID.
        radius=s(n,2.19 if near else 3.84,6.48).exp()
        elev=s(n,-1.,1.)
        z=burst(center,radius,phase,elev)
        for j in range(1 if style in (0,1,2) else 4):
            delay=s(n,22. if near else 2.,146.)+center
            az=s(n,0.,math.tau)
            height=s(n,-1.,1.)
            extra=(delay-center) if near else delay
            a=s(n,.12,.89)*(radius/(radius+extra))
            z=z+a*burst(delay,radius+extra,az,height)
        scale=s(n,-3.72,.09).exp()
        if near and style in (0,2,4):
            scale=s(n,12.,46.)/radius
        if style in (1,3):
            scale*=self.sign(n)
        floor=s(n,-9.8,-4.96).exp()
        z=z+floor*torch.cos(s(n,-math.pi,math.pi)+s(n,.002,.063)*t+
                         s(n,-.072,.072)*x+s(n,-.072,.072)*y)
        return self.observe(z,scale,0.,s(n,-11.,-5.96).exp())


@torch.no_grad()
def bank(device="cuda",role=0,seed=415069,small=False,near=True):
    assert role in range(5)
    a=Source("Thermal1Now",device,seed+role*113)
    n,count=(256,48) if role==0 else (48,1)
    if small:n,count=4,1
    with curriculum.exact():
        out=torch.cat([a.sample(n,style,near) for style in range(6) for _ in range(count)])
    assert out.shape==(6*count*n,4,235) and torch.isfinite(out).all()
    return out
