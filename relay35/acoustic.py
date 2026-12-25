"""Synthetic impulses on a plane cut through a three dimensional medium.

Front speed is in cells per acquisition frame. No location, latency,
clock or room identifier from any recorded array enters these draws.
Windowed source filters, multipath and a later diffuse tail are
independent of the observation layout. Orthogonal control of sampling
period and filter width creates blocks of four physical views.
"""
import math
from pathlib import Path
import torch
import numpy as np
from inverse29.generators import Draw
from relay34.material import MODE,save
from escape30 import curriculum


class Plane(Draw):
    def generate(self,n,shift=0):
        u=self.span
        # Exact geometry in synthetic cell units. Echoes interact.
        # Draw a direction uniformly on the unit sphere, with a
        # second population of paths closer to grazing incidence.
        dt=u(n,.51,1.54)*(1.+self.steps*u(n,.04,.24))
        width=u(n,.74,1.96)*(1.+self.types*u(n,.075,.28))
        tone=u(n,.0,.82)
        c=u(n,.74,1.23)
        offset=u(n,-6.,5.)
        decay=u(n,.05,.55)
        # Shift tests include different clock and scattering laws.
        if shift==1:dt=dt*.77
        if shift==2:width=width*1.21
        if shift==3:decay=decay*.39
        if shift==4:dt=dt*1.32
        dominance=self.unit(n)
        t=self.t*dt-offset
        release=(dominance<.51)
        z=torch.zeros((n,4,395),device=self.device)
        for j in range(24):
            az=u(n,-math.pi,math.pi)
            axis=u(n,-1.,1.)
            mag=(1.-axis.square()).sqrt()
            a,b=mag*torch.cos(az),mag*torch.sin(az)
            radius=u(n,2.47,5.75).exp()
            if shift==5:radius=radius*.55
            radius=radius+2.*j
            r2=radius.square()+self.x.square()+self.y.square()-2.*radius*(self.x*a+self.y*b)
            r=r2.clamp_min(2.).sqrt()
            time=(r-radius)/c
            # Incident path, finite impulse history or a sparse to
            # diffuse mixture. Relative phase across sensors follows
            # from one common travel path for all lags and distances.
            lag=0. if not j else torch.where(release,u(n,-1.,11.)+j*.58,u(n,-8.,8.))
            amplitude=1. if not j else self.normal(n)*torch.where(
                release,(.27+.76*dominance)*torch.exp(-j*decay),.78+.56*dominance)
            phase=(t-time-lag)/width
            x=phase
            band=torch.sinc(x)*(1.+torch.cos(.48*x.clamp(-6.54,6.54)))*.5
            side=torch.sinc(x-1.18)/(1.+.25*(x-1.18).square())
            source=band-tone*side
            z=z+amplitude*source*(radius/r).clamp_max(3.)
        # Avoid leaking source-specific native scales. Scale is
        # synthetic and independent of the apparent travel speed.
        amp=u(n,-4.2,-1.55).exp()
        return self.observe(z,amp,0.,u(n,-10.,-3.5).exp())


def make(folder,split="Study",device="cuda",batches=None):
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    seed=3500891+10007*("Study","Cal","Check").index(split)
    if batches is None:batches={"Study":96,"Cal":6,"Check":12}[split]
    assert batches%6==0
    path=folder/("Room"+split+".npz")
    if path.is_file():return
    sim=Plane(MODE,device,seed)
    rows=[]
    with torch.no_grad(),curriculum.exact():
        for i in range(batches):
            z=sim.generate(512,i%6)
            assert z.shape==(512,4,235)and torch.isfinite(z).all()
            rows.append(z.cpu().numpy())
    a=np.concatenate(rows,0)
    save(path,a,seed=seed,shift=np.repeat(np.arange(batches)%6,512))
    print("impulse",split,a.shape,flush=True)
