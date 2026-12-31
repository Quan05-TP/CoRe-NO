"""Query-dependent spectral prediction by learning which scales persist.

The exterior experiment maps a posterior over the midpoint spectrum
to a posterior over the next spatial change. It accounts for unresolved
mixtures and intentionally cannot recover the sign of a velocity.
"""
from functools import lru_cache
import torch, numpy as np
from . import layout74 as l, cov79 as cv, generator81 as gen
from .design80 import ctr,rms

EPS=1.e-60
NAMES=("Paired86","Marginals86","Shuffled86","Reversed86","Identity86",
       "Fixed86","DensityRatio86","OnlyLatest86","Pooled86","Adaptive86",
       "Fractional86","Scale86","Custom86","SoftShift86","PriorLevel86")
R=len(cv.RADII)
A=len(cv.AXES)
K=cv.K
D=torch.double


@lru_cache(None)
def heat(device):
    # Map angular mass with a periodic kernel on unoriented axes. Compare
    # entire normalized metric tensors, continuous at the isotropic law.
    a,t=np.asarray(cv.AXES).T
    axis=np.stack((np.log(a)*np.cos(2*t),np.log(a)*np.sin(2*t)),1)
    angle=((axis[:,None]-axis[None])**2).sum(-1)
    r=np.log(np.array(cv.RADII))
    gap=r[:,None]-r[None,:]
    rate=np.maximum(0.,1.-np.abs(gap)/1.7)
    freq=np.exp(-.5*(gap/.43)**2)
    soft=np.exp(-.5*angle/.67**2)
    def z(x):return torch.tensor(x,dtype=D,device=device)
    return z(freq),z(soft),z(rate),z(gap)


def compress(x):
    return x.unflatten(-1,(len(cv.WIDTH),R,A,len(cv.NOISE))).sum((-4,-1))


def kernel(v,M,U):
    return (M@v@U).flatten(-2)


def interp(X,Y,Q,G):
    # X and Y are observed probability vectors over scale and shape.
    # Learnt cross operator Q' X'Y. Shrink towards the marginal when
    # a query has poor support. All training windows with the same
    # center as a validation window are omitted by G.
    aa=X@Q.transpose(-1,-2)
    aa=aa.transpose(-1,-2).clamp_min(0.)
    w=aa.pow(2.25)*G
    support=w.sum(-1,True)
    flat=G/G.sum(-1,True)
    w=(w+.23*flat)/(support+.23)
    val=w@Y
    return val,support,w


def packet(h,q,g,chunk=64):
    bank=cv.bank(g,h.device)
    past,y=l.gather(h,g)
    table=torch.cat((past[:,:,0],q),1)
    m,d=gen.packet(table,g)
    initial=h[:,bank.y].double()
    final=h[:,bank.x].double()
    old=.5*(initial+final)
    new=final-initial
    M,U,L,H=heat(h.device)
    B,T=m.shape[:2]
    all0=torch.arange(T,device=h.device)
    keep=((all0[:,None]//5)!=(all0[None,:20]//5)).to(D)
    flat=keep/keep.sum(-1,True)
    reverse=torch.arange(20,device=h.device).view(4,5).flip(0).roll(2,1).reshape(-1)
    prior=bank.prior
    # Re-estimate full spectral evidence for the levels and differences.
    # Unlike a block average the posterior retains all 20 pairs.
    p=bank.estimate(0,old)[1].clamp_min(-140.)
    u=bank.estimate(0,new)[1].clamp_min(-140.)
    X=compress((p*.39+prior).softmax(-1))
    Y=compress((u*.39+prior).softmax(-1))
    xm=bank.estimate(2,m)[1].clamp_min(-140.)
    xd,ed,_=bank.estimate(2,d)
    # Select a rate and axis from midpoint measurements, without relying
    # on observed changes for the conditional prior.
    Q=compress((xm*.57+prior).softmax(-1))
    ix=kernel(X,M,U)
    iy=kernel(Y,M,U)
    iq=kernel(Q,M,U)
    def cosine(v):
        return torch.nn.functional.normalize(v,dim=-1)
    z,s,w=interp(cosine(ix),iy,cosine(iq),keep)
    v0=flat@iy
    # Only the mapping of X to Y is scrambled. Preserve the excluded
    # corner by permuting within corner for all folds.
    perm=reverse.reshape(4,5).flip(0).reshape(-1)
    sh=w@iy.index_select(1,perm)
    rev=interp(cosine(iy),ix,cosine(iq),keep)[0]
    s0=(flat@u).clamp(-130.,0.)
    sm=(flat@p).clamp(-130.,0.)
    id0=iq
    # Calibrate a multiplicative spectral displacement. Use all pairs
    # of radii rather than an unstable single argmax frequency.
    xdist=X.sum(-1)
    ydist=Y.sum(-1)
    delta=(ydist*(xdist@H.T)).sum(-1,True)
    e=flat@delta
    displacement=(-.5*((H-e[...,None])/.50)**2).softmax(-2)
    custom=(displacement@Q@U).flatten(-2)
    # Degree relationship of the two spectral posteriors. A power law
    # in wave number transports a Gaussian log spectrum by a translation.
    logshift=(w@delta)
    flex=(-.5*((H-logshift[...,None])/.47)**2).softmax(-2)
    dynamic=(flex@Q@U).flatten(-2)
    def score(a):
        x=a/(a.amax(-1,True)+EPS)
        t=(x+.016).log().view(B,T,1,R,A,1)
        return t.expand(B,T,len(cv.WIDTH),R,A,len(cv.NOISE)).flatten(-4)
    klog=torch.stack([score(v)for v in (z,v0,sh,rev,id0,custom,dynamic)],-2)
    raw=.76*ed+prior
    fixed=raw+.32*s0
    pooling=raw+.085*s0
    epshare=(s/(s+1.)).clamp_min(.07)
    kr=raw[:,:,None]+1.85*klog
    shared=raw+1.85*score(z/(v0+.03))
    est=pooling+1.25*klog[:,:,0]
    # Penalize a previous likelihood that is inconsistent with the
    # current change posterior. This is a risk of region shift.
    dis=(ed.softmax(-1)*(-s0)).sum(-1,True)
    trust=(1./(1.+(dis/36.).square())).clamp(.0,1.)
    adapted=raw+trust*(1.2*klog[:,:,0]+.21*s0)
    lum=raw+.27*sm
    a0=raw+epshare*1.6*klog[:,:,6]
    logits=torch.stack((kr[:,:,0],kr[:,:,1],kr[:,:,2],kr[:,:,3],kr[:,:,4],fixed,
                      shared,raw,pooling,adapted,est,kr[:,:,5],kr[:,:,6],a0,lum),2)
    label=logits.flatten(0,1)
    out=[]
    for v,x in zip(label.split(chunk),xd.flatten(0,1).split(chunk)):
        center=(x@bank.maps[2][3]).unflatten(-1,(K,16))
        out.append(v.softmax(-1)@center)
    z=ctr(torch.cat(out).unflatten(0,(B,T)))
    r=rms(ctr(d))
    pred=z*(1.45*r[...,None]/rms(z)).clamp_max(1.)[...,None]
    feat=torch.cat((e,logshift,s.log1p(),trust,
                   (flat@(delta.square())-e.square()).clamp_min(0.).sqrt()), -1)
    assert pred.shape==(B,T,len(NAMES),16) and torch.isfinite(pred).all()
    return pred,feat
