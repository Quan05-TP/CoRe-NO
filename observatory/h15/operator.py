"""Transfer from incomplete histories using learned conditional response operators.

A propagator is a joint law on the centered trace and the next signed
interior change. Its precision scores the trace and all leave-one-site-out
tests. Its cross term transports the trace. A trainable low-rank innovation
can reverse an individual coefficient and can create new spatial modes.
"""
import torch,math
from torch import nn
import numpy as np
from . import source,laws,mixture
from .source import rms,norm

def fit_one(x,y,count,it,seed):
    o=mixture.fit(x,y,count,it,seed)
    z=norm(x)[0]
    # Convert the fitted score from whitening coordinates to the quotient.
    U=torch.eye(x.shape[1],device=x.device,dtype=torch.float64)[:,:-1]
    U[-1,:]=-1.
    b=torch.linalg.qr(U).Q
    r=z.double()@b
    d=torch.linalg.eigvalsh(r.T@r/len(r)).clamp_min(.0002)
    o["logdet"]+=d.log().sum()
    return o

def join(parts):
    return {k:torch.cat([row[k]for row in parts]) for k in parts[0]}

def fit_library(samples,plan,count=48,it=12,seed=11,physics=True):
    rows=[]
    for i,(x,y)in enumerate(samples):
        rows.append(fit_one(x,y,count,it,seed+71*i))
    if physics:
        p=laws.tensors(laws.condition(laws.covariance(plan)),samples[0][0].device)
        p["logdet"]+=2*math.log(len(p["gain"]))
        rows.append(p)
    return join(rows)

def stations(plan):
    xy=plan[:,:2]
    distinct,ids=np.unique(xy,axis=0,return_inverse=True)
    ids=ids.ravel()
    return np.eye(len(distinct))[ids].T.astype("f4")

def loo(prec,plan):
    # With the constant in the nullspace, the residual for a deleted group
    # is inv(P_gg) @ P_g @ z. Groups share one spatial location at all times.
    m=torch.as_tensor(stations(plan),device=prec.device)
    same=m.T@m
    a=prec.double()
    b=torch.linalg.solve(a*same,a)
    return b.float(),m

def mlp(d,w,o):
    return nn.Sequential(nn.Linear(d,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,o))

def register(module,items):
    for k,v in items.items():
        module.register_buffer(k,v.detach().contiguous(),persistent=False)

class Transport(nn.Module):
    """Amortized signed alignment, per-scale combination and value prediction."""
    def __init__(self,lib,plan,variant="Path",width=64):
        super().__init__()
        self.variant=variant
        self.n=len(lib["gain"])
        device=lib["gain"].device
        self.dim=dim=len(plan)
        basis=laws.dct().to(device)
        # The latent maps are never exposed with physics or component labels.
        gain=lib["gain"]@basis
        a,b=loo(lib["prec"],plan)
        marginal=(basis.T@lib["prior"]@basis).diagonal(dim1=1,dim2=2)
        post=(basis.T@lib["resid"]@basis).diagonal(dim1=1,dim2=2)
        floor=post.clamp_min(1.e-10)
        maps=dict(precision=lib["prec"].reshape(-1,dim).T,
                  gain=gain.transpose(1,2).reshape(-1,dim).T,
                  logdet=lib["logdet"],basis=basis,
                  innov=a.reshape(-1,dim).T,
                  post=floor,fr=(1-post/marginal.clamp_min(1.e-10)).clamp(0,1),
                  signal=lib["gain"].square().mean((1,2)).clamp_min(1.e-10).log(),
                  clips=a.square().sum(-1).clamp_min(1.e-9).log().mean(-1))
        register(self,maps)
        self.local=mlp(8,width,34)
        self.correction=mlp(dim+11,128,48)
        self.gain_head=mlp(11,width,2)
        self.temp=nn.Parameter(torch.tensor(0.))
        self.correction[-1].weight.data.zero_()
        self.correction[-1].bias.data.zero_()
        self.local[-1].weight.data.zero_()
        self.local[-1].bias.data.zero_()

    def diagnostics(self,z):
        n=self.n
        b=len(z)
        q=((z@self.precision).view(b,n,-1)*z[:,None]).sum(-1).clamp_min(.00001)/(self.dim-1)
        ll=-.5*(self.logdet+q.log()*(self.dim-1))
        score=(ll-ll.max(1,keepdim=True).values).clamp_min(-80.)
        innovation=(z@self.innov).view(b,n,-1)
        err=rms(innovation).squeeze(-1).log()
        ratio=innovation.abs().amax(-1)*(-err).exp()
        raw=(z@self.gain).view(b,n,-1)
        resid=q[:,:,None]*self.post
        expected=resid.mean(-1).log()
        amp=rms(raw).squeeze(-1).log()
        feat=torch.stack((score*.05,err,ratio*.25,expected*.1,amp*.2,
            self.signal.expand_as(ll)*.1,self.clips.expand_as(ll)*.1,
            self.fr.mean(-1).expand_as(ll)),-1)
        return raw,resid,score,feat


    def forward(self,z):
        raw,resid,score,feat=self.diagnostics(z)
        s=self.variant
        if s=="NoCheck":
            feat=feat.clone()
            feat[:,:,1:3]=0.
        u=self.local(feat)
        temp=1.+2.*torch.sigmoid(self.temp)
        base=score[:,:,None]/temp
        weights=torch.softmax(base+u[:,:,:16],dim=1)
        scale=1.+1.5*torch.tanh(u[:,:,16:32])
        if s=="Unaligned":
            scale=torch.ones_like(scale)
        if s=="Pooled":
            weights=torch.softmax(base,dim=1).expand_as(raw)
        mean=(weights*scale*raw).sum(1)
        spread=(weights*(raw-mean[:,None]).square()).sum(1)
        post=(weights*resid).sum(1)
        mass=(weights*self.fr).sum(1)
        diffuse=-(weights*weights.clamp_min(1.e-9).log()).sum(1)
        context=(weights.mean(-1)[:,:,None]*feat).sum(1)
        aux=torch.stack((rms(mean).log(),rms(z[:,:8]-z[:,8:16]).log(),
                         rms(z[:,:8]).log()),-1).squeeze(1)
        context=torch.cat((context,aux),-1)
        out=self.correction(torch.cat((z,context),-1))
        sigma=(post+spread+1.e-7).sqrt()
        sign=out[:,:16].tanh()
        adjust=.6*torch.tanh(out[:,16:32])
        value=out[:,32:]
        if s=="NoResidual":
            sign=sign*0
            adjust=adjust*0
        pred=mean*(1+adjust)+.45*sigma*sign
        hh=torch.stack((mean.abs()/sigma,pred.abs()/sigma,
             mass,(spread/(post+spread+1.e-7)),diffuse*.2,
             sigma.log()*.2,aux[:,1,None].expand_as(pred)*.25,
             context[:,1,None].expand_as(pred),context[:,2,None].expand_as(pred),
             context[:,7,None].expand_as(pred),value),-1)
        v=self.gain_head(hh)
        correction=.7*torch.tanh(v[:,:,0])
        logits=v[:,:,1]
        if s=="NoValue":correction=correction*0
        out=pred*(1+correction)
        return out@self.basis.T,logits,out,sigma

def objective(p,y):
    # Trajectory loss; vanishing increments do not create infinite weights.
    return (rms(p-y)/(.25+rms(y))).mean()

def loss(model,z,y):
    p,q,a,s=model(z)
    if model.variant=="NoValue":return objective(p,y)
    v=(y@model.basis).detach()
    # Actual improvement per mode over holding the state fixed.
    delta=(2*a.detach()*v-a.detach().square())
    target=(delta>0).float()
    mask=(a.detach().abs()>1.e-7).float()
    return objective(p,y)+.012*(mask*(torch.nn.functional.softplus(q)-q*target)).mean()
