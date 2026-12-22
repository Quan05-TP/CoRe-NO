"""Predict the actual conditional gain using calibrated source outcomes.

Two estimates share an identical observable feature vector. One learns
the probability of a positive gain. The other fits the two clipped first
moments of positive and negative gain on a relative scale and their net
sign. Both can be evaluated on any frozen point estimator.
"""
import torch,numpy as np
from torch import nn
from observatory.h15 import modalcheck,laws
from observatory.h15.source import norm,rms

def describe(model,x):
    p,a,f,s=modalcheck.features(model,x)
    z=norm(x)[0]
    lag=rms(z[:,:8]-z[:,8:16])
    zr=z[:,:8]-z[:,8:16]
    var=rms(zr-zr.mean(1,keepdim=True))
    local=rms(z[:,:4]-z[:,[1,0,3,2]])
    v=torch.cat([rms(z[:,:4]),rms(z[:,4:8]),rms(zr[:,:4]),rms(zr[:,4:]),
                 local,rms(z[:,:4]-z[:,4:8]),rms(a[:,1:]),rms(a[:,4:]),lag,var],1)
    feat=torch.cat([f,v[:,None].expand(-1,16,-1).clamp_min(1.e-5).log()*.2],2)
    return a,feat,s

def costs(y,a):
    # Positive d is a win over Hold for this mode. Clipping keeps a few
    # nearly static cases from monopolizing the relative-risk estimates.
    d=2*y*a-a.square()
    # Sign of conditional mean d is determined by conditional E[y | x].
    # Use fixed units conditional on measured features, never normalize by
    # y here. Predict the signed target projected onto the forecast.
    unit=rms(a).clamp_min(1.e-3)
    u=(a.abs()+.08*unit).clamp_min(1.e-4)
    b=(d/(unit*u)).clamp(-18.,18.)
    return d,b

def exact_delta(a,y):
    # Margin in the final trajectory-level loss of changing just one mode,
    # evaluated at the full estimate. Negative means that mode hurts.
    err=(a-y).square().sum(1,keepdim=True)
    return (err+2*a*y-a.square()).clamp_min(0.).sqrt()-err.sqrt()

class Gain(nn.Module):
    def __init__(self,h=56):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(26,h),nn.SiLU(),nn.Linear(h,h),
                               nn.SiLU(),nn.Linear(h,6))
    def forward(self,f):
        z=self.net(f)
        return z[...,0],nn.functional.softplus(z[...,1]),nn.functional.softplus(z[...,2]),z[...,3],z[...,4],z[...,5]

def train(a,f,y,seed,steps=1490,batch=384):
    g=torch.Generator(device=f.device).manual_seed(seed)
    torch.manual_seed(seed)
    model=Gain().to(f.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.004,fused=f.is_cuda)
    U=laws.dct().to(f.device)
    target=y@U
    d,b=costs(target,a)
    d1=(exact_delta(a,target)/(.02+rms(a))).clip(-3.,3.)
    benefit=b.relu()
    harm=(-b).relu()
    label=(d>0).float()
    res=(target-a).abs().clamp_min(1.e-6).log()*.25
    ids=torch.arange(batch,device=f.device)%len(f)
    def step():
        p,u,v,w,scale,correction=model(f[ids])
        binary=nn.functional.binary_cross_entropy_with_logits(p,label[ids])
        # Poisson deviance for continuous nonnegative quantities targets
        # their means and is finite in the presence of exact zeros.
        def dev(score,t):return (score-t*(score+1.e-6).log()).mean()
        avg=dev(u,benefit[ids])+dev(v,harm[ids])
        loss=binary+.16*avg+1.5*(w-d1[ids]).square().mean()+.3*(scale-res[ids]).square().mean()
        corrected=(1.+.85*correction.tanh())*a[ids]
        loss=loss+3.*(rms(corrected-target[ids])/(.25+rms(target[ids]))).mean()
        loss.backward()
        return loss
    graph=None
    if f.is_cuda:
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            step()
        graph=torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            loss=step()
    for indices in torch.randint(len(a),(steps,batch),device=a.device,generator=g).unbind():
        ids.copy_(indices)
        if graph is not None:graph.replay()
        else:
            optimizer.zero_grad(set_to_none=True)
            loss=step()
        optimizer.step()
    if not torch.isfinite(loss):raise ValueError("invalid modal fit")
    return model.eval()

@torch.no_grad()
def readout(cal,a,f,s):
    p,u,v,w,d,c=cal(f)
    U=laws.dct().to(a.device).T
    result={"raw":a,"positive":a*(p>=0.),"mean":a*(u>=v),"rmse":a*(w>=0.),
            "adjust":a*(1.+.85*c.tanh())}
    out={k:(x@U)*s for k,x in result.items()}
    return dict(**out,prob=p.sigmoid(),gain=u-v,margin=w,scale=(4*d).clamp(-22,8).exp()*s)
