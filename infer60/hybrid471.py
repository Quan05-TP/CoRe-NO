"""Learned quadrature steering with local innovations and case-wise noise calibration."""
import sys
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from . import echo467 as e,steer469 as s
NAMES=("joint","plain2","beam","deblur","nodrift","onlylocal","notaper","analytic2")
def spectrum(x):
    # The training distribution supplies all moments. No test-set quantities.
    with torch.no_grad():
        d=torch.fft.rfft(x/x.std(),dim=1,norm="ortho")
        power=d.abs().square().mean((0,2))
        return F.avg_pool1d(power[None,None],5,1,2)[0,0].clamp_min(.001)
def filter_trace(x,prior):
    w=torch.fft.rfft(x,dim=1,norm="ortho")
    noise=w[:,85:].abs().square().mean((1,2),keepdim=True)
    gain=prior[None,:,None]/(prior[None,:,None]+noise)
    return torch.fft.irfft(w*gain,n=271,dim=1,norm="ortho")
class Combo(nn.Module):
    def __init__(self,x,key):
        super().__init__()
        self.key=key
        self.register_buffer("prior",spectrum(x))
        self.steer=s.Steering("time_fk"if key=="nodrift"else "steer")
        self.local=nn.Sequential(e.block(2,24,(7,3),(2,1)),e.block(24,32,(5,3),(2,2)),e.Residual(32),
                  e.block(32,48,3,2),e.Residual(48),e.block(48,64,3,2),e.Residual(64),nn.AdaptiveAvgPool2d((12,1)))
        self.beam=nn.Sequential(nn.Conv1d(60,64,7,2,3,bias=False),nn.BatchNorm1d(64),nn.SiLU(),
            nn.Conv1d(64,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.SiLU(),
            nn.Conv1d(64,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.SiLU(),
            nn.Conv1d(64,64,5,1,2,bias=False),nn.BatchNorm1d(64),nn.SiLU(),nn.AdaptiveAvgPool1d(12))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(1536,128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,9))
    def forward(self,x):
        a=filter_trace(x,self.prior)if self.key not in ("plain2","notaper")else x
        b=e.analytic(a).imag
        loc=self.local(torch.stack([a,b],1)).squeeze(-1)
        if self.key=="onlylocal":z=loc
        elif self.key=="analytic2":z=self.beam(torch.cat([a,b,(a.square()+b.square()).log1p()],-1).transpose(1,2))
        elif self.key in ("plain2","deblur"):z=self.beam(torch.cat([a,a,a],-1).transpose(1,2))
        else:z=self.beam(self.steer(a).transpose(1,2))
        m=torch.cat([z if self.key=="beam"else loc,z],1)
        return self.head(m)
def build(x,y,key,seed):
    torch.manual_seed(seed)
    m=e.Model(x,y,"resnet")
    m.net=Combo(x,key)
    m.key=key
    return m.to(x.device)
if __name__=="__main__":
    from . import screen468 as d
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    here=sys.modules[__name__]
    if job=="summary":d.summary(root,home,here,471)
    else:d.screen(root,home,int(job),here,1100)
