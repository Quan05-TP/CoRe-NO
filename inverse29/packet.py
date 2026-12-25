"""Finite-duration wave transport, inferred from one exterior history.

The point of this experiment is to distinguish a coherent arrival from a
large-variance oscillator. For a Gaussian packet, or for a differentiated
Gaussian with the same energy width, transport along a point-source travel
coordinate is explicit. No location or carrier parameter comes from test
metadata. The observed part first fits the two phase quadratures and a
constant level. Infer the instantaneous field increment on the unsensed
target by evaluating those same two quadratures at later travel times.
"""
import numpy as np
import torch
from . import physics


def parameters(n=16384,seed=172913):
    # Fixed space-filling design. Source radii, lateral displacements,
    # orientation, velocity, source timing, bandwidth and spreading.
    assert n%4==0
    u=torch.quasirandom.SobolEngine(8,scramble=True,seed=seed).draw(n//4).double()
    depth=9.6*(4.5**u[:,0])
    offset=(u[:,1]-.5)*24.
    speed=.55*(5.6**u[:,2])
    t0=11.*u[:,3]-5.5
    freq=.55*(4.8**u[:,4])
    width=.26+.45*u[:,5]
    spread=u[:,6]*.81
    kind=(u[:,7]>.62).double()
    return torch.stack((depth,offset,speed,t0,freq,width,spread,kind),1)


def template(g,r,turn):
    x,y,t=g.T
    x,y=x-9.5,y-9.5
    x,y=((x,y),(-x,-y),(y,-x),(-y,x))[turn]
    depth,offset,speed,t0,freq,width,spread,ricker=r.split(1,1)
    base=(depth.square()+offset.square()).sqrt()
    radius=((x-offset).square()+(y+depth).square()).sqrt()
    time=(radius-base)/speed+t0-t
    phase=freq*time
    scale=(radius/base).clamp(.21,5.).pow(-spread)
    env=scale*torch.exp(-.5*(phase*width).square())
    a,b=env*phase.cos(),env*phase.sin()
    arg=phase*.61
    gauss=scale*torch.exp(-.5*arg.square())
    p=(1.-arg.square())*gauss
    q=arg*(1.-arg.square()/3.)*gauss*1.5
    return torch.stack((a+ricker*(p-a),b+ricker*(q-b)),1)


def build(mode,n=16384,device="cpu",reverse=False):
    g=torch.as_tensor(physics.geometry(mode),device=device)
    if reverse:
        # A falsification: transport the fitted phase backward past t=0
        # at the target only. Fit on exactly the same observed carrier.
        g=g.clone()
        g[75:,2]*=-1.
    r=parameters(n).to(device)
    # One observation scale integrated out using a common variance model.
    # The same level and two quadrature gains are fitted on every path.
    v=torch.cat([template(g,r,j)for j in range(4)])
    obs=v[:,:,:75]
    obs=obs-obs.mean(2,keepdim=True)
    target=v[:,:,75:91]-v[:,:,91:]
    return obs.contiguous(),target.contiguous(),r.repeat(4,1)


def whiten(bank,noise=.42):
    obs,target,r=bank
    h=obs@obs.transpose(1,2)
    mat=h+torch.eye(2,device=h.device,dtype=h.dtype)*noise
    a,b,c=mat[:,0,0],mat[:,1,0],mat[:,1,1]
    disc=a*c-b.square()
    eye=torch.zeros_like(mat)
    eye[:,0,0]=(c/disc).sqrt()
    eye[:,1,1]=c.rsqrt()
    eye[:,0,1]=-b/(c*disc).sqrt()
    # eye.T @ eye = inverse(mat)
    U=(eye@obs).flatten(0,1).T.contiguous()
    W=(eye@target).flatten(0,1).contiguous()
    logvol=(disc/(noise**2)).log()
    return U,W,logvol,r


def posterior(x,bank,temperature=.65):
    U,W,d,r=bank
    z=x.double()-x.double().mean(1,keepdim=True)
    s=z.square().sum(1,keepdim=True).clamp_min(1.e-40).sqrt()
    a=((z/s)@U).view(len(z),-1,2)
    fit=a.square().sum(2)
    evidence=-.5*(d[None]+74.*(1.-fit).clamp_min(1.e-6).log())
    weight=evidence*temperature
    w=torch.softmax(weight,1)
    output=(w[:,:,None]*a).flatten(1)@W*s
    peak=fit.amax(1,keepdim=True)
    support=torch.logsumexp(weight,1,keepdim=True)-np.log(len(d))
    theta=w@r
    unc=(w@r.square()-theta.square()).clamp_min(0.)
    stats=torch.cat((peak,support,theta,unc,w.reshape(len(x),4,-1).sum(2)),1)
    return output,stats
