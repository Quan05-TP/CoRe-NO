"""Counterfactual changes in a moving vector field on multiple scales.

A steady incompressible 3-D shear or vortex transports an arbitrary
passive scalar. The out-of-plane speed is hidden. Static backgrounds
vary separately. Analytically invert the flow and evaluate the same
initial field in four spatial and temporal views. The additive frame
profile models stationary foregrounds and is not transported. This
source is a controlled transfer problem, never called thermal DNS.
"""
import torch
import numpy as np
import math
from inverse29.generators import Draw
from relay34.material import MODE,save
from escape30 import curriculum


class Flow(Draw):
    def latent(self,n):
        u=self.span
        # The observation plane is z=0. Nonuniform horizontal speed
        # uses a cross-stream coordinate conserved by the flow.
        theta=u(n,-math.pi,math.pi)
        return dict(a=theta.cos(),b=theta.sin(),rho=u(n,.21,1.67),
                    v=u(n,-4.8,.33).exp(),rotation=u(n,-.52,.52),
                    offset=u(n,-.9,.9),x0=u(n,-6.,6.),y0=u(n,-6.,6.),
                    shear=u(n,-2.7,2.7),w=u(n,-1.9,1.9),
                    whorl=self.unit(n)<.52,phase=u(n,-math.pi,math.pi))

    def parcel(self,x,y,z,t,p):
        a,b=p["a"],p["b"]
        l=a*x+b*y-p["x0"]
        h=-b*x+a*y-p["y0"]
        radius=(l.square()+h.square())*.013
        v=p["v"]
        f=p["offset"]+p["shear"]*torch.sin(p["rho"]*h+p["phase"])
        angle=(p["rotation"]*v/(.37+radius))*t
        c,s=angle.cos(),angle.sin()
        m=torch.where(p["whorl"],c*l+s*h,l-v*f*t)
        r=torch.where(p["whorl"],-s*l+c*h,h)
        u=z-t*p["w"]*v
        m=m+p["x0"]
        r=r+p["y0"]
        return a*m-b*r,b*m+a*r,u

    def draw(self,n,shift):
        u=self.span
        p=self.latent(n)
        dt=(u(n,-.47,.47)+self.steps*u(n,.12,.64)).exp()
        dx=(u(n,-.72,.55)+self.types*u(n,.19,.5)).exp()
        if shift==1:p["v"]=p["v"]*.06
        if shift==2:p["w"]=p["w"]*4.
        if shift==3:p["whorl"]=p["whorl"]|True
        if shift==4:dx=dx*.33
        if shift==5:dt=dt*6.
        x,y,t=dx*self.x,dx*self.y,dt*self.t
        a,b,c=self.parcel(x,y,0.,t,p)
        length=u(n,-1.8,1.25).exp()
        layers=self.unit(n)<.36
        tilt=torch.where(layers,u(n,.08,.6),1.)
        z=0.
        for i in range(18):
            k=length*(1.+i*.31)
            alpha=u(n,-math.pi,math.pi)
            current=a*alpha.cos()*tilt+b*alpha.sin()+c*u(n,-1.3,1.3)
            z=z+torch.cos(k*current+u(n,-math.pi,math.pi))*self.normal(n)/(1.+i*.37)
        profile=u(n,-.09,-.005)*torch.where(layers,1.,0.)
        amp=u(n,-4.8,-1.85).exp()
        z=.74*z
        noise=u(n,-12.,-3.4).exp()
        out=self.observe(z,amp,u(n,-.12,.75),noise)
        slope=y[:,:,:75]*profile
        out[:,:,:75]=out[:,:,:75]+slope
        return out


LABEL="Shear"


@torch.no_grad()
def generate(folder,split="Study",device="cuda",batches=None,batch=256):
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(LABEL+split+".npz")
    if path.is_file():return
    off=("Study","Cal","Check").index(split)
    batches=batches or (192,6,12)[off]
    assert batches%6==0
    seed=3620749+off*14087
    sim=Flow(MODE,device,seed)
    rows=[]
    with curriculum.exact():
        for j in range(batches):
            z=sim.draw(batch,j%6)
            assert z.shape==(batch,4,235)and torch.isfinite(z).all()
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
    sim=Flow(MODE,"cpu",36207)
    p=sim.latent(9)
    xy=[sim.normal(9)for _ in range(3)]
    t,u=sim.unit(9),sim.unit(9)
    a=sim.parcel(*xy,t+u,p)
    b=sim.parcel(*sim.parcel(*xy,t,p),u,p)
    torch.testing.assert_close(a,b,atol=3.e-6,rtol=2.e-6)
    with torch.enable_grad():
        def flow(xyz):
            return torch.cat(sim.parcel(*xyz.split(1,1),t,p),1).squeeze(2)
        J=torch.autograd.functional.jacobian(flow,torch.cat(xy,1))
    mats=J[torch.arange(9),:,torch.arange(9),:,0]
    torch.testing.assert_close(torch.linalg.det(mats),torch.ones(9),atol=.00001,rtol=.00001)
    for s in range(6):
        z=sim.draw(3,s)
        assert z.shape==(3,4,235)and torch.isfinite(z).all()
    print("verified shear and vortex volume, composition and shape")
