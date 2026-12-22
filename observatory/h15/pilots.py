"""Source-only active design. Learn expected actual gains for 59 readings
conditioned on the same 16-value pilot. Policy output does not reveal any
side information beyond the selected measurements or their locations.
"""
import torch
from torch import nn
import numpy as np
from .source import rms,norm

def features(x):
    z,sd=norm(x[:,:16])
    a=z[:,:8]
    b=z[:,8:16]
    v=a-b
    d=rms(v)
    return torch.cat([a,b,v/(d+.04),d,.25*d.log(),rms(a[:,:4]),rms(a[:,4:]),
        rms(v[:,:4]),rms(v[:,4:]),rms(a[:,::2]-a[:,1::2]),
        rms(a[:,[0,1,4,5]]-a[:,[2,3,6,7]])],1)

class Decision(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(32,80),nn.SiLU(),nn.Linear(80,80),
                               nn.SiLU(),nn.Linear(80,n))
    def forward(self,x):return self.net(features(x))

def target(pilot,y,estimates):
    # Fixed common denominator for all actions. It is computed within a
    # single source example and never available during deployment.
    s=norm(pilot[:,:16])[1]
    size=rms(y)
    err=rms(y[:,None,:]-estimates).squeeze(-1)
    return ((size-err)/(size+.25*s)).clamp(-2.,1.)

def fit(pilot,y,predictions,seed,steps=2200,batch=512,lr=.0015):
    torch.manual_seed(seed)
    model=Decision(predictions.shape[1]).to(pilot.device)
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.015)
    gen=torch.Generator(device=pilot.device).manual_seed(seed+90)
    target_y=target(pilot,y,predictions)
    x=features(pilot)
    for k in range(steps):
        m=torch.randint(len(x),(batch,),device=x.device,generator=gen)
        estimate=model.net(x[m])
        delta=estimate-target_y[m]
        loss=delta.square().mean()+(delta-delta.mean(-1,keepdim=True)).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    model.eval()
    return model
