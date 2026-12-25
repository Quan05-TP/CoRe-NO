"""Inhomogeneous exchange on an unobserved transport scale.

Steady background stratification with a small forced response. Use a
smooth stream function psi with random compact width. Its derivative
supplies the linearized vertical velocity and has zero integral on the
line. A localized layer, a single-signed source and a
locally conservative doublet resolve several different ambiguities.
No mask, missing-region coordinates, test label or observation type
enters the continuous law. Observation points sample its solution.
"""
import math
import torch
import numpy as np
from inverse29.generators import Draw
from relay34.material import MODE,save
from escape30 import curriculum


def gate(p,q,width,center,wall,side):
    # Thermal boundary layer or reactive patch centered on a material
    # interface. Its offset and normal vary independently of sensors.
    a=(p-center)/wall
    b=(q-side)/wall
    region=torch.maximum(a.abs(),b.abs())
    return torch.sigmoid((region-.76)/width)


def profile(u,v,style):
    a=(-.5*u.square()).exp()
    b=(-.5*v.square()).exp()
    if style==0:return a*b
    if style==1:return u*a*b
    if style==2:return (1.-u.square())*a*b
    if style==3:return (1.-u.square())*a
    if style==4:return (1.-.5*(u.square()+v.square()))*a*b
    if style==5:return a
    raise ValueError(style)


class Stream(Draw):
    def draw(self,n,style):
        s=self.span
        dx=(s(n,-.56,.42)+self.types*s(n,.15,.53)).exp()
        dt=(s(n,-.71,.2)+self.steps*s(n,.2,.69)).exp()
        x,y,t=self.x*dx,self.y*dx,self.t*dt
        a=s(n,-math.pi,math.pi)
        a=torch.where(self.unit(n)<.42,torch.where(self.unit(n)<.5,
            0.,math.pi/2.)+self.normal(n)*.06,a)
        p=x*a.cos()+y*a.sin()
        q=-x*a.sin()+y*a.cos()
        length=s(n,-.92,1.56).exp()
        vertical=s(n,-.35,2.83).exp()
        speed=s(n,-4.94,-.42).exp()
        rhythm=s(n,-5.44,-.71).exp()
        hot=s(n,-.1,.7)
        slope=s(n,-4.,-.6).exp()*self.sign(n)
        v=0.
        field=0.
        jolt=0.
        width=s(n,.026,.19)
        wall=s(n,4.,13.)
        center=s(n,-2.7,2.7)
        sidewall=s(n,-2.7,2.7)
        shell=gate(p,q,width,center,wall,sidewall)
        if style in (0,3,5):
            # Shells may occupy a whole row, a corner, or neither.
            shell=s(n,.004,.18)+(1.-s(n,.0,.2))*shell
        elif style==4:
            # Compensating exchange between bulk and layer.
            shell=shell-s(n,.12,.75)
        else:shell=1.
        for j in range(5):
            scale=s(n,-.9,.9).exp()
            radius=length*scale
            tang=vertical*scale
            origin=s(n,-10.,10.)
            side=s(n,-8.,8.)
            drive=speed*self.normal(n)
            rise=speed*self.normal(n)*.61
            u=(p-origin-drive*t)/radius
            w=(q-side-rise*t)/tang
            gain=self.normal(n)*s(n,-1.3,.28).exp()
            phase=s(n,-math.pi,math.pi)
            temporal=phase+t*rhythm
            # Phi(t) is the closed-form factor of a harmonic
            # mode transported with (drive,rise).
            # A spatial derivative or Laplacian integrates to zero
            # prior to applying any heterogeneous exchange gate.
            v=v+gain*temporal.sin()*profile(u,w,style)
            if j<2:
                field=field+.27*self.normal(n)*torch.tanh((p-origin)/radius)
                jolt=jolt+self.normal(n)*torch.cos((p+2.*q)/s(n,.21,2.5)-drive*t)
        # A weak overlapping flow prevents degenerate exact zero
        # increments infinitely far from every exchange layer.
        weak=s(n,-6.,-1.75).exp()
        force=s(n,-2.8,.66).exp()
        static=slope*torch.tanh(q/s(n,2.,11.))+field
        z=static+force*(v*shell+weak*jolt)
        amp=s(n,-4.52,-.82).exp()
        noise=s(n,-12.7,-5.1).exp()
        return self.observe(z,amp,hot,noise)


LABEL="Layered"


@torch.no_grad()
def generate(folder,split="Study",device="cuda",batches=None,batch=256):
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(LABEL+split+".npz")
    if path.is_file():return
    off=("Study","Cal","Check").index(split)
    batches=batches or (96,6,12)[off]
    assert batches%6==0
    seed=3642457+off*18521
    sim=Stream(MODE,device,seed)
    rows=[]
    with curriculum.exact():
        for j in range(batches):
            z=sim.draw(batch,j%6)
            assert z.shape==(batch,4,235) and torch.isfinite(z).all()
            rows.append(z.cpu().numpy())
    save(path,np.concatenate(rows),seed=seed,shift=np.repeat(np.arange(batches)%6,batch))


def tests(folder,split):
    assert split in ("Cal","Check")
    with np.load(folder/(LABEL+split+".npz"))as z:
        for j in range(6):
            a=z["values"][z["shift"]==j].reshape(-1,235)
            yield LABEL+str(j),(a[:,:75],a[:,75:]),np.arange(len(a))//4


def check():
    torch.set_num_threads(1)
    x=torch.linspace(-11.,11.,2401,dtype=torch.double)
    sim=Stream(MODE,"cpu",3642151)
    for j in range(6):
        if j in (1,2,3):
            assert abs(torch.trapz(profile(x,x*0.,j),x))<1.e-11
        if j==4:
            assert abs(torch.trapz(torch.trapz(profile(x[None],x[:,None],j),x),x))<1.e-11
        z=sim.draw(12,j)
        assert z.shape==(12,4,235) and torch.isfinite(z).all()
    print("exchange checks",len(x))
