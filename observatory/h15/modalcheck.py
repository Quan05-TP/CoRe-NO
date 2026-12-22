"""Conditional probability of improving over zero increment in each mode.

The calibration fit consumes only fresh source predictions from a frozen
predictor. Projection on a DCT coefficient gives the exact improvement
2*y*a - a*a (positive iff this prediction beats holding that mode).
"""
import numpy as np,torch
from torch import nn
from . import laws
from .source import rms,norm

def describe(z,p,frames=None,masses=None):
    u=laws.dct().to(z.device)
    a=p@u
    if frames is not None:
        # Recombine cellwise probabilities before taking advantage of
        # orientation differences. A contrast is not a confidence interval.
        alt=frames@u
        b=alt.mean(1)
        c=alt.std(1,unbiased=False)
        d=(alt.sign()*a[:,None].sign()).mean(1)
        w=masses.square().sum(1).mean(1,keepdim=True)
    else:
        b=a
        c=a*0
        d=c
        w=c[:,:1]
    size=rms(a)
    pilot=rms(z[:,:8]-z[:,8:16])
    recent=rms(z[:,::2][:,:8]-z[:,1::2][:,:8])
    rate=rms(z[:,:8])
    band=torch.arange(16,device=z.device)
    j=(band//4).float()
    k=(band%4).float()
    col=lambda v:v.expand_as(a)
    log=lambda v:(v.abs()+1.e-5).log()*.25
    f=[log(a),log(c),log(b),a.abs()/(c+a.abs()+.001),d,col(w),log(b-a),
       col(log(size)),col(log(pilot)),col(log(recent)),col(log(rate)),col(j/3.),col(k/3.),
       col((j+k==0).float()),log(a/(size+.001)),log(size/(pilot+.001)).expand_as(a)]
    return torch.stack(f,2),a

def value(a,y):
    return 2*a*y-a*a

def features(model,x,batch=512):
    z,s=norm(x)
    rows=[]
    with torch.no_grad():
        for t in z.split(batch):
            if hasattr(model,"components"):
                p,oriented,w=model.components(t)
                f,a=describe(t,p,oriented,w)
            else:
                p=model(t)
                f,a=describe(t,p)
            rows.append((p,a,f))
    return (*[torch.cat(v)for v in zip(*rows)],s)

class Certificate(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                               nn.Linear(width,3))
    def forward(self,f):
        prob,logerr,coef=self.net(f).unbind(-1)
        return prob,logerr,1.+.75*coef.tanh()

def fit(f,a,y,seed,steps=1550,batch=384):
    torch.manual_seed(seed)
    model=Certificate().to(f.device)
    g=torch.Generator(device=f.device).manual_seed(seed+271)
    optim=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.003)
    Y=y@laws.dct().to(f.device)
    truth=(value(a,Y)>0).float()
    gross=(Y-a).abs().clamp_min(1.e-6).log()*.25
    for i in range(steps):
        idx=torch.randint(len(f),(batch,),generator=g,device=f.device)
        logits,lr,coef=model(f[idx])
        loss=nn.functional.binary_cross_entropy_with_logits(logits,truth[idx])
        err=(lr-gross[idx]).square().mean()
        residual=rms(coef*a[idx]-Y[idx])/(.25+rms(Y[idx]))
        loss=loss+.25*err+4.*residual.mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    model.eval()
    return model

def infer(cal,f,a):
    logits,sd,co=cal(f)
    return dict(prob=logits.sigmoid(),scale=(sd*4.).exp(),factor=co,corrected=(co*a)@laws.dct().to(a.device).T)
