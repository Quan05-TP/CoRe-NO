"""Full-history competitors with block-held-out residual kriging.

Historical outcomes are at exterior proxy centers. They never include a
response on the query square. Model selection uses only these 20 examples.
"""
from functools import lru_cache
import torch,numpy as np
from . import layout74 as l,adapt74 as base,network80 as nn,cov79 as cv
from . import shell75 as s
from .passage import difference
def norm(x):return x.square().mean(-1).sqrt()


def ctr(x):return x-x.mean(-1,True)

D=torch.double
EPS=1.e-62
CONTROL=("H53","AKR","Trace","TraceJ0","Kriging")
EXT=("History","Gated","Tuned","RBF","Residual","Shrink")
NAMES=tuple(k+tag for k in CONTROL for tag in ("",*EXT))


def stages(h,g):
    # Use every history address as a covariate or a past response.
    # A fold has 15 training pairs and five held-out pairs. Its current
    # packets have 75 values. The actual application has 20 train pairs.
    x,y=l.gather(h,g)
    return x,y


def signals(x,g):
    _,a,b=s.sensor(g,0)
    lo=x[...,b].double()
    hi=x[...,a].double()
    delta=hi-lo
    prev=lo[...,:9]-x[...,:9].double()
    level=.5*(hi+lo)
    def whiten(u):
        z=ctr(u)
        return z/norm(z).clamp_min(1.e-30)[...,None]
    amp=norm(ctr(delta))+.1*norm(ctr(prev))+.01*norm(delta)
    feat=torch.cat((whiten(delta),.34*whiten(prev),.43*whiten(level)),-1)
    return feat,amp.clamp_min(1.e-30)[...,None],delta.mean(-1,True)


def hold(r):
    return r.unflatten(1,(4,5)).sum(2)


def inner(a,b):
    return a@b.transpose(-1,-2)


def smooth(x,q,g,obs):
    # Conditional mean weights by kernel/regularization pair. A(i,j) is
    # zero exactly when i and j are in the same exterior corner during CV.
    h,v=signals(x,g),signals(q,g)
    a=h[0]
    b=v[0]
    n=a.size(1)
    # Regularization is proportional to the exterior burst/noise
    # estimate in that training block. It is absent from every test row.
    # Each of the 97 pairs includes a midpoint and increment. The 9
    # earlier measurements provide a second difference and mean drift.
    lo,hi,early,_,_=nn.keys(g,obs.device)
    prev=obs[:,lo].double()
    succ=obs[:,hi].double()
    e=obs[:,early].double()
    rate=norm(ctr(succ-prev))
    activity=norm(ctr(.5*(prev+succ)))
    acc=norm(succ[:,:,:9]-2.*prev[:,:,:9]+e)
    local=norm(ctr(succ[:,:,:33]-prev[:,:,:33]))
    burst=((rate+.15*acc+.01*activity+1.e-32)/(local+.01*activity+1.e-32))
    uncertainty=burst.sqrt().clamp(.45,4.)
    def gram(y):
        corr=inner(y,a)/40.
        dist=(y.square().sum(-1,True)+a.square().sum(-1)[:,None])/40.-2.*corr
        rbf=torch.exp(-.64*dist.clamp_min(0.))
        return torch.stack((corr,rbf,.5*(corr+rbf**3)),1)
    K=gram(a)
    z=gram(b)
    eye=torch.eye(n,device=a.device,dtype=D)
    reg=K.new_tensor((.02,.18,1.25))
    R=torch.diag_embed(uncertainty)
    A=K[:,:,None]+reg[:,None,None]*R[:,None,None]
    A=A.flatten(1,2)
    Z=z.repeat_interleave(3,1)
    # The per-example regularizer is local. For a deletion, the
    # retained kernel and regularizers contain no held-out addresses.
    # Block-inverse residual formula is exact for the three training
    # corners. Force zeros on the target corner to remove roundoff.
    P=torch.linalg.inv_ex(A)[0]
    pieces=P.view(len(P),9,4,5,4,5)
    idx=torch.arange(4,device=a.device)
    blocks=pieces[:,:,idx,:,idx,:].permute(1,2,0,3,4)
    L=-torch.linalg.solve_ex(blocks,P.unflatten(-2,(4,5)))[0].flatten(-3,-2)
    mask=(torch.arange(n,device=a.device)//5)
    L=L*(mask[:,None]!=mask[None])
    return L,Z@P,h[1],v[1]


def expand(x):
    return x.unsqueeze(-2)


def residual(train,actual,x,y,q,g,obs):
    # Every column is treated independently. No borrowing across baseline
    # names (e.g. tuning Trace cannot use H53).
    a,b,u,v=smooth(x,q,g,obs)
    t=ctr(y)
    tr=ctr(train)
    te=ctr(actual)
    du=(t[:,:,None]-tr)/u[:,:,None]
    gain=(t[:,:,None]*tr).sum((1,3))/(
           tr.square().sum((1,3))+.03*t.square().sum((1,2))[:,None]).clamp_min(EPS)
    extra=torch.einsum("bmij,bjkr->bimkr",b,du)*v[:,:,None,None,:]
    past=torch.einsum("bmij,bjkr->bimkr",a,du)*u[:,:,None,None,:]
    ed=norm(tr[:,:,None]+past-t[:,:,None,None])
    err=norm(t).sum(1)[:,None,None]
    ld=ed.sum(1)/err.clamp_min(EPS)
    ref=norm(tr-t[:,:,None]).sum(1)/err[:,0].clamp_min(EPS)
    val=(ld+.015).log()
    weight=(-18.*torch.cat(((ref+.015).log()[:,None],val),1)).softmax(1)
    pred=te+(extra*weight[:,None,1:,:,None]).sum(2)
    mask=ld.argmin(1)[:,None,None,:,None]
    best=extra.gather(2,mask.expand(len(q),q.shape[1],1,te.shape[2],16)).squeeze(2)
    hard=te+best
    tuned=te+best*(ld.amin(1)<ref)[:,None,:,None]
    smooth0=te+extra[:,:,4]
    linear=te+extra[:,:,1]
    shrink=te*gain[:,None,:,None].clamp(-.25,1.25)
    fields=torch.stack((te,hard,pred,tuned,smooth0,linear,shrink),-2)
    return (fields+actual.mean(-1,True).unsqueeze(-2)).flatten(-3,-2)


def calibrate(h,q,g,proxy,current):
    x,y=stages(h,g)
    return residual(proxy,current,x[:,:,0],y,q,g,h)


def raw(anchor,g,x):
    from .compare74 import baseline,LINEAR
    z=baseline(x.detach().cpu().numpy(),g,0)
    ref=torch.as_tensor(z[:,:,[LINEAR.index(k)for k in CONTROL[2:]]],device=x.device)
    return torch.cat((base.h53(anchor,x,g,0)[:,:,None,:],
                      base.akr(x,g,0)[:,:,None,:],ref.double()),-2)


def predict(h,q,g,anchor):
    x,y=stages(h,g)
    both=torch.cat((x[:,:,0],q),1)
    P=raw(anchor,g,both)
    z=calibrate(h,q,g,P[:,:20],P[:,20:])
    assert z.shape==(len(h),q.size(1),len(NAMES),16)
    return z
