"""Response reconstruction with a reference-dependent bound on the neural update.

All fit tensors are computed on the selected training objects once. Prediction
never accesses query labels. A unit in a weighted response dictionary costs
more when the reference operator has small singular values along that unit.
"""
import math
import torch
from torch import nn


def check(test, message):
    if not test:
        raise ValueError(message)


def coordinate(q):
    a=2*q-1
    x,y=a.unbind(-1)
    r2=x*x+y*y
    r=(r2+1e-10).sqrt()
    return torch.stack((torch.ones_like(x),x,y,x*x,x*y,y*y,r,x*r2,y*r2,
                        x**3,y**3,r2*r2,8*x*x*y*y-r2*r2,4*x*y*(x*x-y*y)),dim=-1)


def valid_inputs(d):
    if 'y' in d or d['sy'].numel():
        raise ValueError('Only external observations are allowed')


def scale_fit(x,mask,axes):
    w=mask.unsqueeze(-1).double()
    v=x.double()
    n=w.sum(axes).clamp_min(1)
    mu=(v*w).sum(axes)/n
    sd=((v-mu).square()*w).sum(axes)/n
    sd=sd.sqrt()
    return mu.float(),torch.where(sd>1.e-6*(1+mu.abs()),sd,torch.ones_like(sd)).float()


def summaries(x,mask):
    """Moments at boundary faces and two integration scales per input axis."""
    p=x[...,:2]
    v=x[...,2:]
    t=torch.cat((p,1-p),-1)
    moments=torch.cat((torch.ones_like(t[...,:1]), 2*p-1,
                       torch.cos(math.pi*2*p),torch.cos(math.pi*3*p),
                       torch.exp(-7*t),torch.exp(-35*t),torch.exp(-160*t)),dim=-1)
    weights=moments*mask[...,None]
    weights=weights.transpose(1,2)
    weights=weights/weights.abs().sum(2,keepdim=True).clamp_min(1e-6)
    return (weights@v).flatten(1)


def transfer(x,mask,q):
    """Compact, screened and log potentials and relative position moments."""
    p=x[...,:2]
    v=x[...,2:]
    diff=q[:,:,None]-p[:,None]
    r2=diff.square().sum(-1)
    m=mask[:,None].to(v)
    inv=m/(r2+.0004)
    near=inv.pow(1.5)
    total=near.sum(2,keepdim=True).clamp_min(1e-7)
    a=near/total
    h=m/(r2+.05)
    h=h/h.sum(2,keepdim=True).clamp_min(1e-7)
    log=-.5*(.0004+r2).log()*m/m.sum(2,keepdim=True).clamp_min(1.)
    d=(r2+.0004).sqrt()
    mean_diff=(diff*a[...,None]).sum(2)
    return torch.cat((a@v,h@v,log@v,(a*diff[...,0]/d)@v,(a*diff[...,1]/d)@v,
                      mean_diff,(a*d).sum(2,keepdim=True), (log.sum(2,keepdim=True))),dim=-1)


def dictionary(z,q,local):
    """Tensor-product trial space with a smoothness penalty on higher orders."""
    sp=coordinate(q)
    z1=z[:,:12]
    z2=(z[:,:5,None]*z[:,None,:5]).flatten(1)
    p=torch.cat((torch.ones_like(z[:,:1]),z1,.3*z2),dim=1)
    term=(sp[:,:,:7,None]*p[:,None,None,:]).flatten(-2)
    cubic=(sp[:,:,7:,None]*p[:,None,None,:5]).flatten(-2)
    return torch.cat((term,.25*cubic,local,.5*local*sp[:,:,1:2],
                      .5*local*sp[:,:,2:3],.5*local*z[:,None,:1]),-1)


def solve(phi,y,w,lam):
    """Regularized normal equations. Mass is normalized within each object."""
    a=phi.flatten(0,1).double()
    b=y.flatten(0,1).double()
    weight=w.flatten().double()[:,None]
    weight=weight/weight.sum().clamp_min(1e-12)
    h=a.T@(a*weight)
    L=torch.linalg.cholesky(h+torch.eye(h.shape[0],device=h.device,dtype=h.dtype)*lam)
    coef=torch.cholesky_solve(a.T@(weight*b),L)
    return coef.float(),L


def bound(phi,L,lam):
    """Bound amplification of a residual direction by the ridge power function."""
    z=torch.linalg.solve_triangular(L,phi.flatten(0,1).double().T,upper=False)
    return (math.sqrt(lam)*z.norm(dim=0)).view(*phi.shape[:2],1).float()


def allowance(a,epsilon=1.):
    """Largest shift increasing squared worst-case discrepancy by <= epsilon."""
    return epsilon/(a+torch.sqrt(a.square()+epsilon))


def sectors(q):
    # Four contiguous regions of the physical domain, removed across objects.
    return (q[...,0]>=.5).long()+2*(q[...,1]>=.5).long()


class Reference(nn.Module):
    def __init__(self,train,lam=.0003):
        super().__init__()
        self.lam=lam
        def keep(name,value):
            self.register_buffer(name,value.detach().contiguous())
        with torch.no_grad():
            x=train['x']
            mask=train['xm']
            v=x[...,2:]
            mu,sd=scale_fit(v,mask,(0,1))
            keep('mu',mu)
            keep('sd',sd)
            x=self.normalize(train)
            h=summaries(x,mask)
            mean=h.double().mean(0)
            g=h.double()-mean
            _,s,right=torch.linalg.svd(g,full_matrices=False)
            # A smoother normalization for weak, nearly collinear directions.
            div=((s*s/max(len(g)-1,1))+.002).sqrt()
            proj=(right[:20].T/div[:20])
            if proj.shape[1]<20:
                proj=torch.nn.functional.pad(proj,(0,20-proj.shape[1]))
            keep('center',mean.float())
            keep('proj',proj.float())
            z=self.drivers(x,mask)
            q=train['q']
            geo=torch.cat([transfer(xx,mm,qq) for xx,mm,qq in
                            zip(x.split(24),mask.split(24),q.split(24))])
            gm,gs=scale_fit(geo,train['w']>0,(0,1))
            keep('gm',gm)
            keep('gs',gs)
            local=self.local(geo)
            ft=dictionary(z,q,local)
            beta,L=solve(ft,train['y'],train['w'],lam)
            keep('beta',beta)
            keep('L',L)
            power=bound(ft,L,lam)
            center=torch.quantile(power[train['w']>0],.9).clamp_min(.001)
            keep('radius',center)

    def normalize(self,d):
        x=d['x']
        a=((x[...,2:]-self.mu)/self.sd).clamp(-8,8)
        return torch.cat((x[...,:2],a),dim=-1).masked_fill(~d['xm'][...,None],0.)

    def drivers(self,x,mask):
        return ((summaries(x,mask)-self.center)@self.proj).clamp(-5,5)

    def local(self,g):
        return ((g-self.gm)/self.gs).clamp(-5,5)

    @torch.no_grad()
    def prepare(self,d):
        valid_inputs(d)
        x=self.normalize(d)
        q=d['q']
        z=self.drivers(x,d['xm'])
        local=self.local(transfer(x,d['xm'],q))
        phi=dictionary(z,q,local)
        amp=bound(phi,self.L,self.lam)/self.radius
        mean=phi@self.beta
        return dict(global_z=z,geo=local,positions=coordinate(q),base=mean,
                    amplification=amp,known=d['cm'])

    @torch.no_grad()
    def blocked(self,train,feat):
        """Predict every training query without any labels from its sector.

        If a sector has all labels, remove an entire fold of objects instead.
        Normalizers are fixed at the training-panel level throughout.
        """
        q=train['q']
        phi=dictionary(feat['global_z'],q,feat['geo'])
        folds=sectors(q)
        used=train['w']>0
        if torch.unique(folds[used]).numel()<2:
            folds=(torch.arange(len(q),device=q.device)%4)[:,None].expand_as(folds)
        y=torch.zeros_like(feat['base'])
        a=torch.zeros_like(feat['amplification'])
        for j in range(4):
            take=(folds==j)&used
            if not take.any():
                continue
            w=train['w'].masked_fill(take,0.)
            beta,L=solve(phi,train['y'],w,self.lam)
            held=phi[take].unsqueeze(0)
            y[take]=(held@beta)[0]
            a[take]=bound(held,L,self.lam)[0]/self.radius
        return dict(feat,base=y,amplification=a)


class Response(nn.Module):
    """A reference fit plus a nonlinear correction in a spatially varying ball."""
    def __init__(self,width=128,variant='Response'):
        super().__init__()
        self.variant=variant
        self.condition=nn.Sequential(nn.Linear(20,width),nn.SiLU(),nn.Linear(width,2*width))
        self.geom=nn.Sequential(nn.Linear(14+34+4+1,width),nn.SiLU(),nn.Linear(width,width))
        self.mix=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.head=nn.Sequential(nn.SiLU(),nn.Linear(width,4))
        if variant not in ('Response','Free','Direct','InSample'):
            raise ValueError(variant)

    def forward(self,d):
        if 'y' in d:
            raise ValueError('labels in latent packet')
        a=d['amplification']
        y=d['base']
        scale,bias=self.condition(d['global_z']).chunk(2,-1)
        feat=torch.cat((d['positions'],d['geo'],y.clamp(-5,5),torch.log1p(a)),dim=-1)
        local=self.geom(feat)
        h=local*(1+scale[:,None])+bias[:,None]
        delta=self.head(h+self.mix(h))
        if self.variant=='Direct':
            return delta
        if self.variant=='Free':
            return y+delta
        # The allowed neural increment decreases as the data cease to
        # constrain this evaluation functional. Identical budget per channel.
        radius=allowance(a)
        return y+radius*torch.tanh(delta/radius.clamp_min(1e-7))
