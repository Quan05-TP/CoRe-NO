"""Time-dependent cross-aperture interference, with equiparametric fixed-array controls."""
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from . import echo467 as e
NAMES=("steer","no_phase","no_cross","time_fk","spatial","energy","plain","kernel")
class Steering(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.key=key
        # Spatial modes are initialized in cycles per aperture. A variable dip is
        # identified by combining quadrature and the offset phase in a shared bank.
        off=torch.linspace(-.475,.475,20)
        self.register_buffer("x",off)
        self.register_buffer("tau",torch.arange(271)/270.)
        self.register_buffer("k",torch.arange(-10.,10.)[:,None])
        self.delta=nn.Parameter(torch.zeros(20,1))
        self.drift=nn.Parameter(torch.zeros(20,1))
        self.taper=nn.Parameter(torch.zeros(20,20))
    def forward(self,x):
        if self.key=="plain":return torch.cat([x,x,x],-1)
        if self.key=="spatial":
            p=torch.fft.fft(x,norm="ortho").abs()
            return torch.cat([p,p,p],-1)
        if self.key=="energy":
            p=e.analytic(x).abs()
            return torch.cat([p,p,p],-1)
        if self.key=="kernel":
            p=torch.fft.fft2(x,norm="ortho").abs()
            return torch.cat([p,p,p],-1)
        z=e.analytic(x)
        u,v=z.real,z.imag
        if self.key=="no_phase":
            u=z.abs()
            v=torch.zeros_like(u)
        # The imaginary quadrature supplies the direction of phase progression.
        frequency=self.k+self.delta.tanh()
        if self.key!="time_fk":
            frequency=frequency+3.5*self.drift.tanh()*(self.tau-.5)
        else:
            frequency=frequency.expand(-1,271)
        phi=2*torch.pi*frequency.t()[:,:,None]*self.x
        w=F.softmax(self.taper,dim=-1).clamp_min(1.e-12).sqrt()
        a=(torch.cos(phi)*w).transpose(1,2)
        b=(torch.sin(phi)*w).transpose(1,2)
        u=u.transpose(0,1)
        v=v.transpose(0,1)
        r=torch.bmm(u,a)+torch.bmm(v,b)
        s=torch.bmm(v,a)-torch.bmm(u,b)
        power=r.square()+s.square()
        diag=(u.square()+v.square())@w.square().t()
        cross=(power-diag)
        if self.key=="no_cross":
            h=diag
            out=torch.cat([r,s,h],-1)
        else:
            # Relative, signed interference from distinct sensors plus log energy.
            out=torch.cat([torch.log1p(power),cross/(diag+.5),torch.log1p(diag)],-1)
        return out.transpose(0,1)
class Read(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.steer=Steering(key)
        self.back=e.Gather()
        self.back.net[0]=nn.Conv1d(60,64,7,stride=2,padding=3,bias=False)
    def forward(self,x):
        return self.back(self.steer(x))
def build(x,y,key,seed):
    torch.manual_seed(seed)
    m=e.Model(x,y,"gather")
    m.key=key
    m.net=Read(key)
    return m.to(x.device)
if __name__=="__main__":
    from . import screen468 as d
    import sys
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    here=sys.modules[__name__]
    if job=="summary":d.summary(root,home,here,469)
    else:d.screen(root,home,int(job),here,1150)
