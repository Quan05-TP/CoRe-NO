"""Fit an angular mixture of space-time laws on development trajectories.

Each component learns a *joint* covariance of projected histories and future
changes. Matching the shape of the observed trace, rather than its energy,
allows latent scale and phase to vary between trajectories. Conditions can
be inferred using incomplete histories. A query never refits the library.
"""
import math
import torch
from . import laws
from .source import rms,norm

@torch.no_grad()
def fit(x,y,components=16,iterations=8,seed=1,chunk=8192):
    z,s=norm(x)
    n,d=z.shape
    # A global, invertible preconditioner on the scalar quotient space.
    # Work in the first d-1 centered coordinates using an orthogonal transform.
    device=z.device
    b=torch.eye(d,device=device,dtype=torch.float64)[:,:-1]
    b[-1,:]=-1.
    u=torch.linalg.qr(b).Q
    obs=(z.double()@u)
    c=obs.T@obs/n
    ev,rot=torch.linalg.eigh(c)
    P=u@rot/(ev.clamp_min(.0002).sqrt()[None])
    obs=(z.double()@P).float()
    amp=rms(obs).clamp_min(.08)
    v=obs/amp
    response=((y/s)/amp).clamp(-5.,5.)
    K=components
    j=torch.Generator(device=device).manual_seed(seed)
    seeds=v[torch.randint(n,(K,),generator=j,device=device)]
    score=(v@seeds.T).abs()
    w=torch.softmax(score*.4,1)
    # Spherical Gaussian scale integrated out per component. Regularize by
    # shrinking the covariance and the conditional map to the population.
    I=torch.eye(d-1,device=device,dtype=torch.float64)
    vc=torch.cat([v,response],1).double()
    prior=vc.T@vc/n
    for it in range(iterations+1):
        counts=w.double().sum(0)
        h=counts/counts.sum()
        scatter=vc.new_zeros((K,vc.shape[1],vc.shape[1]))
        for start in range(0,n,chunk):
            a=vc[start:start+chunk].float()
            t=w[start:start+chunk].T
            scatter+=(a.T@(t[:,:,None]*a)).double()
        scatter=scatter/counts[:,None,None].clamp_min(1.)
        q=scatter[:,:d-1,:d-1]
        damp=(1100./(counts+1100.)+.02).clamp(.02,.85)
        if it==iterations:
            joint=(1.-damp[:,None,None])*scatter+damp[:,None,None]*prior
            q=joint[:,:d-1,:d-1]+.014*I
        else:
            q=(1.-damp[:,None,None])*q+damp[:,None,None]*I
        precision=torch.linalg.inv(q)
        ld=torch.linalg.slogdet(q)[1]
        if it==iterations:break
        rows=[]
        for a in v.split(chunk):
            ener=((a@precision.float())*a).sum(-1).T.clamp_min(.01)
            logits=-.5*(ld[None,:].float()+(d-1)*ener.log())+h.clamp_min(1.e-6).log().float()
            rows.append(torch.softmax(logits/(1.03 if it<iterations//2 else 1.),-1))
        w=torch.cat(rows)
    cross=joint[:,:d-1,d-1:]
    m=precision@cross
    marginal=joint[:,d-1:,d-1:]
    r=marginal-cross.transpose(1,2)@m
    return dict(prec=(P@precision@P.T).float(),logdet=(ld-2*h.clamp_min(1.e-8).log()).float(),
                gain=(P@m).float(),resid=r.float(),prior=marginal.float())

def predict(x,o,temp=1.,penalty=0.):
    z,s=norm(x)
    mu,q,lo,p=laws.posterior(z,o,temp)
    avg=(p[:,:,None]*mu).sum(1)
    if penalty:
        var=(p[:,:,None]*(mu-avg[:,None]).square()).sum(1).mean(-1,keepdim=True)
        sig=avg.square().mean(-1,keepdim=True)
        avg=avg*sig/(sig+penalty*var+1.e-12)
    return avg*s
