"""Propagate local signed signals alongside cross-offset phase and travel-time scores."""
from pathlib import Path
import sys,torch,numpy as np
from torch import nn
from torch.nn import functional as F
from . import echo467 as e
from . import steer469 as s
NAMES=("lag","power","fixed","real","analytic","speed","diff","gap")
def channel(x):return x[:,None]
def rel(u,v,offset):
    a=u.roll(-offset,2);b=v.roll(-offset,2)
    energy=u.square()+v.square()
    c=(energy+energy.roll(-offset,2)+.5)
    mask=(torch.arange(20,device=u.device)+offset<20).float()
    return [mask*2.*(u*a+v*b)/c,mask*2.*(u*b-a*v)/c]
class Phase(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.key=key
        self.base=e.Image(False)
        self.base.front[0]=e.block(8,24,(7,3),(2,1))
    def forward(self,x):
        k=self.key
        z=e.analytic(x)
        u,v=z.real,z.imag
        p=torch.log1p(u.square()+v.square())
        if k=="lag":a=[x,v,p,*rel(u,v,1),*rel(u,v,2),rel(u,v,4)[0]]
        elif k=="fixed":a=[x,v,p,*rel(u,v,1),*rel(u,v,3),rel(u,v,6)[0]]
        elif k=="power":a=[x,v,p,x.square(),v.square(),x*v,p.sqrt(),p.tanh()]
        elif k=="real":a=[x]*8
        elif k=="analytic":a=[x,v]*4
        elif k=="speed":
            fx=torch.fft.fft(z,dim=-1,norm="ortho").abs()
            a=[x,v,p,fx.log1p(),*rel(u,v,1),*rel(u,v,3)]
        elif k=="diff":
            a=[x,v,p,x-x.roll(1,-1),x-x.roll(1,1),v-v.roll(1,-1),v-v.roll(1,1),z.abs()]
        else:
            d=torch.fft.fft(x,dim=1)
            f=torch.fft.fftfreq(271,device=x.device)
            tone=d*((f.abs()>.043)&(f.abs()<.181))[:,None]
            y=torch.fft.ifft(tone,dim=1).real
            w=e.analytic(y)
            a=[x,y,w.imag,w.abs().log1p(),*rel(y,w.imag,1),*rel(y,w.imag,2)]
        return self.base(torch.stack(a,1))
def build(x,y,key,seed):
    torch.manual_seed(seed)
    m=e.Model(x,y,"resnet")
    m.net=Phase(key)
    m.key=key
    return m.to(x.device)
if __name__=="__main__":
    from . import screen468 as d
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    here=sys.modules[__name__]
    if job=="summary":d.summary(root,home,here,470)
    else:d.screen(root,home,int(job),here,1100)
