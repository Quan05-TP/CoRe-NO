"""H291. Minimum worst relative error for a finite response set.

Use the dual over a simplex with pairwise, exact line-search steps.
Each iterate gives an achievable upper bound and a dual lower bound.
A zero member forces abstention. Small numerical dual gaps certify
the finite problem only, never membership of an unseen truth.
"""
import torch,numpy as np
from .design80 import ctr
D=torch.double
# A narrow exterior-fit band, a wider band and a very strict band.
BANDS=((1.45,2.e-5),(2.,.00015),(1.1,3.e-6))
FIELDS=("radius","lower","size","fraction","dispersion","mismatch","effective","evidence",
        "factor","bound","age","rate","decay","edge","spread","distance")
NAMES=("Ball","Robust","Stopped","Shrink","Soft","Medoid","Mean","Sign","Best","Relative",
       "Wide","Tight","WideRobust","TightRobust","Residual","Uniform","Half","LeastSquares","Absolute")


def center(y,ok,iters=192,trace=False):
    # For normalized predictions with nonzero response, the inner
    # minimizer for dual weights w is b/a, a=sum(w/norm^2), b=sum(w*y/norm^2).
    assert y.ndim==3 and ok.shape==y.shape[:2]and ok.any(1).all()
    n,m,h=y.shape
    dev=y.device
    size=y.square().sum(2)
    scale=size.masked_fill(~ok,0.).amax(1)
    tiny=size<=scale[:,None]*1.e-24
    zero=(tiny&ok).any(1)
    a=scale[:,None].clamp_min(1.e-200).sqrt()
    z=y/a[:,:,None]
    z=z.masked_fill(~ok[...,None],0.)
    norm=z.square().sum(2).clamp_min(1.e-24)
    ids=torch.arange(n,device=dev)
    # Translation of dual variables to the weights of the primal
    # barycentre. Maximizing the dual is equivalent to minimizing
    # ||sum w z||^2 / sum w ||z||^2 for w in the simplex.
    w=ok.double()/ok.sum(1,True)
    upper=z.new_ones((n,))
    lower=z.new_zeros((n,))
    out=z.new_zeros((n,h))
    for j in range(iters):
        v=(w[...,None]*z).sum(1)
        mass=(w*norm).sum(1)
        vv=v.square().sum(1)
        u=(1.-vv/mass).clamp(0.,1.)
        e=(v[:,None]-z).square().sum(2)/norm
        s=e.masked_fill(~ok,-1.)
        high,idx=s.max(1)
        lower=torch.maximum(lower,u)
        out=torch.where((high<upper)[:,None],v,out)
        upper=torch.minimum(high,upper)
        if j==iters-1:break
        # Pairwise exchange is descending for the fractional objective
        # iff the gradient component at the receiver is smaller.
        g=norm*(u[:,None]-e)
        donor=g.masked_fill(w<=0.,-torch.inf).argmax(1)
        take=g.masked_fill(~ok,torch.inf).argmin(1)
        d=z[ids,take]-z[ids,donor]
        diff=norm[ids,take]-norm[ids,donor]
        slope=(v*d).sum(1)
        length=d.square().sum(1)
        # Along an exchange of mass t, the optimum solves
        # length*diff*t^2 + 2*length*mass*t + 2*slope*mass - diff*vv = 0.
        c=(diff*vv-2.*slope*mass).clamp_min(0.)
        q=length*mass
        denom=q+(q.square()+length*diff*c).clamp_min(0.).sqrt()
        amount=torch.minimum(w[ids,donor],c/denom.clamp_min(1.e-60))
        amount=amount.masked_fill((upper-lower<=1.e-15)|zero|(donor==take),0.)
        w[ids,donor]-=amount
        w[ids,take]+=amount
    v=out*a
    v[zero]=0.
    upper[zero]=1.
    # Tiny nonzero candidates are conservatively treated as zero.
    lower[zero]=0.
    exact_zero=((size==0)&ok).any(1)
    lower[exact_zero]=1.
    assert (lower<=upper+1.e-9).all()
    assert torch.isfinite(v).all()
    return v,upper.sqrt(),lower.sqrt()


def safe(q,delta):
    # Inversion in the unit sphere gives an exact expression for
    # relative mismatch. This is its radius-only sharp counterpart.
    s=(1.-q.square()).clamp_min(0.).sqrt()
    t=(1.-delta.square()).clamp_min(0.).sqrt()
    gap=s*t-q*delta
    good=(q.square()+delta.square()<1.)&(delta>=0.)
    scale=torch.where(good,gap/(s*t).clamp_min(1.e-15),0.).clamp(0.,1.)
    bound=torch.where(good,q*t+s*delta,1.)
    return scale,bound


def verify():
    dev="cuda"
    pair=torch.tensor([[[1.,0.],[3.,0.]],[[1.,0.],[-2.,0.]],[[1.,0.],[0.,1.]],
                       [[1.,0.],[0.,0.]],[[.5,0.],[.5,0.]]],device=dev,dtype=D)
    valid=torch.ones_like(pair[:,:,0],dtype=torch.bool)
    v,q,l=center(pair,valid,30)
    target=pair.new_tensor([[1.5,0.],[0.,0.],[.5,.5],[0.,0.],[.5,0.]])
    opt=pair.new_tensor([.5,1.,.5**.5,1.,0.])
    for x,y in zip((v,q,l),(target,opt,opt)):torch.testing.assert_close(x,y,atol=1.e-7,rtol=1.e-7)
    q=torch.linspace(0.,1.,511,device=dev,dtype=D)
    delta=torch.linspace(0.,.999,41,device=dev,dtype=D)[:,None]
    t=(1.-q.square()).sqrt()
    w,u=safe(q,delta)
    # Two unit witnesses (t,+/-q) attain the bound, including abstention.
    test=((w*t-t).square()+q.square()).sqrt()+delta*w*t
    torch.testing.assert_close(test,u,rtol=1.e-8,atol=1.e-8)
    return float((test-u).abs().max())


def region(y,p,rel,abs0):
    admissible=p<=(p.amin(1,True)*rel+abs0)
    z,upper,lower=center(y,admissible)
    size=y.norm(dim=2)
    exact=(z[:,None]-y).norm(dim=2)/size.clamp_min(1.e-100)
    assert ((exact.masked_fill(~admissible,0.).amax(1)-upper)<=1.e-8).all()
    return z,upper,lower,admissible


def decide(bank,aux):
    y=ctr(bank.flatten(0,1))
    v=aux.flatten(0,1)
    p=v[:,:,4]
    n=len(y)
    arr=torch.arange(n,device=y.device)
    j=p.argmin(1)
    best=y[arr,j]
    state=v[arr,j]
    a=p.amin(1)
    mismatch=(.005+2.5*a.sqrt()).clamp_max(1.)
    allbands=[region(y,p,*b)for b in BANDS]
    z,q,lower,ok=allbands[0]
    w,u=safe(q,mismatch)
    delta=lambda x:w[:,None]*x
    cost=(y[:,:,None]-y[:,None]).norm(dim=3)
    size=y.norm(dim=2).clamp_min(1.e-30)
    def medoid(distance):
        mx=distance.masked_fill(~ok[:,None],0.).amax(2).masked_fill(~ok,torch.inf)
        return y[arr,mx.argmin(1)]
    def mean(t):return (t[...,None]*y).sum(1)/t.sum(1,True)
    z2=mean(ok.double())
    soft=mean((p+.00001).pow(-3.)*ok)
    uniform=mean((p+.00001).pow(-3.))
    least=mean(ok.double()/size.square())
    per=medoid(cost/size[:,None])
    absolute=medoid(cost)
    keep=(u<.95)[:,None]
    spread=(size.amax(1)-size.amin(1))/size.amax(1)
    broad,tight=[item[0]for item in allbands[1:]]
    broadZ,tightZ=[x*safe(r,mismatch)[0][:,None]for x,r,l,m in allbands[1:]]
    candidates=[z,delta(z),keep*z,delta(best),soft,per,z2,z2*(q<.99)[:,None],best,
                delta(per),broad,tight,broadZ,tightZ,best/(1.+(a[:,None]/.1).square()),uniform,
                .5*best,least,absolute]
    evidence=torch.stack((q,lower,ok.sum(1),ok.double().mean(1),spread,mismatch,z.norm(dim=1)/size[arr,j],
              a,w,u,state[:,3],state[:,5],state[:,6],state[:,7],state[:,10],(best-z).norm(dim=1)),1)
    pred=torch.stack(candidates,1)
    assert pred.size(1)==len(NAMES)and evidence.size(1)==len(FIELDS)
    assert pred.isfinite().all()and evidence.isfinite().all()
    # Direct check of the worst error over the union of relative balls.
    err=(pred[:,1,None]-y).norm(dim=2)+mismatch[:,None]*pred[:,1].norm(dim=1,keepdim=True)
    excess=(err/size).masked_fill(~ok,0.).amax(1)-u
    assert excess.max()<1.e-8,float(excess.max())
    return tuple(x.unflatten(0,(-1,2))for x in (pred,evidence,ok))
