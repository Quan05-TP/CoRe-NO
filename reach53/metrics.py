"""Window losses, spatial components, reliability and intervention diagnostics.

All subtractions and reductions here are float64, including for float32
measurements and predictions. A zero target window retains its numerator.
"""
import numpy as np
from scipy.stats import rankdata
from .frames import dct

METRICS=("spatial","full","mixed")
BANDS=("constant","first","remaining")
COMPONENTS=BANDS+("spatial","full")
MOMENTS=("target2","fit2","inner","error","target")
RETAIN=(.25,.5,.75,1.)
BINS=10


def loss(x):
    """Per-window RMS after or before removing the patch mean."""
    x=np.asarray(x,dtype=np.float64)
    assert x.shape[-1]==16
    full=np.sqrt(np.mean(x*x,axis=-1))
    delta=x-x.mean(-1,keepdims=True)
    spatial=np.sqrt(np.mean(delta*delta,axis=-1))
    return np.stack((spatial,full,.8*spatial+.2*full),-1)


def ratios(a,b):
    x,y=np.broadcast_arrays(a,b)
    return np.divide(x,y,out=np.full(x.shape,np.nan),where=y!=0.)


def units(values,idx,count):
    """Reduce only the window dimension. Input is (..., window, metric)."""
    assert values.shape[-2]==len(idx)
    assert np.all((idx>=0)&(idx<count))
    val=np.moveaxis(values,-2,0)
    out=np.zeros((count,)+val.shape[1:],dtype=np.float64)
    np.add.at(out,idx,val)
    return np.moveaxis(out,0,-2)


def parts(x):
    # Project after removing the uniform value to enforce exact zero on
    # a constant patch despite floating-point cosine roundoff.
    x=np.asarray(x,dtype=np.float64)
    mu=x.mean(-1,keepdims=True)
    t=x-mu
    basis=dct().astype(float)
    # Reorthogonalize in double precision, preserving the original order.
    ortho=np.linalg.qr(basis)[0]
    v=t@ortho[:,1:]
    return (4.*mu,v[...,:2],v[...,2:])


def components(x):
    v=parts(x)
    return np.stack([np.linalg.norm(a,axis=-1)/4. for a in v],-1)


def decompose(y,pred):
    """Per-window energies, cross products and errors on five subspaces."""
    a=parts(y)
    b=parts(pred)
    def energy(t,f):
        return np.stack(np.broadcast_arrays((t*t).sum(-1),(f*f).sum(-1),(t*f).sum(-1)),axis=-1)/16.
    channels=np.stack([energy(t,f)for t,f in zip(a,b)],-2)
    allparts=np.concatenate([channels,channels[...,1:,:].sum(-2,keepdims=True),
                             channels.sum(-2,keepdims=True)],-2)
    # Norms from the actual differences avoid cancellation at a close fit.
    def norms(t):
        q=np.stack([np.linalg.norm(x,axis=-1)/4. for x in t],-1)
        return np.concatenate([q,np.linalg.norm(q[...,1:],axis=-1,keepdims=True),
                               np.linalg.norm(q,axis=-1,keepdims=True)],-1)
    e=norms([x-z for x,z in zip(a,b)])
    s=norms(a)
    e,s=np.broadcast_arrays(e,s)
    return np.concatenate([allparts,e[...,None],s[...,None]],-1)


def align(summary):
    """Shared-slope oracle. Negative-slope allowance is diagnostic only."""
    t,f,d,e,s=np.moveaxis(summary,-1,0)
    # When a prediction is identically zero there is no fitted direction.
    # The oracle still has exactly zero attainable benefit in that case.
    oracle=ratios(d*d,t*f)
    oracle=np.where((f==0.)&(t>0.),0.,oracle)
    return dict(reduction=ratios(2*d-f,t),cosine=ratios(d,np.sqrt(t*f)),
                amplitude=np.sqrt(ratios(f,t)),slope=ratios(d,f),
                corrected=oracle,gain_penalty=oracle-ratios(2*d-f,t),
                unaligned=1.-oracle,risk=ratios(e,s))


def corr(a,b):
    x=a-a.mean()
    y=b-b.mean()
    denom=np.sqrt((x*x).sum()*(y*y).sum())
    return float((x*y).sum()/denom)if denom else np.nan


def auc(win,ranks):
    pos=float(win.sum())
    neg=len(win)-pos
    if min(pos,neg)==0.:return np.nan
    return float((ranks[win].sum()-pos*(pos+1.)/2.)/(pos*neg))


def keep_weights(confidence,ratio):
    n=len(confidence)
    if ratio==1.:return np.ones(n)
    m=n*ratio
    k=n-int(np.ceil(m))
    cutoff=np.partition(confidence,k)[k]
    weights=(confidence>cutoff).astype(float)
    edge=confidence==cutoff
    weights[edge]=(m-weights.sum())/edge.sum()
    assert abs(weights.sum()-m)<1.e-7 and np.all((weights>=0.)&(weights<=1.))
    return weights


RISK_FIELDS=("win","prob","brier","constant_brier","auc","rank_radius","coverage",
             "radius","rmse","error","target","ece","gain_rank","gain_mean")
SELECT_FIELDS=("fraction","rmse","error","target","risk","win","cover")


def reliability(signal,error,info):
    """One band. Tied predicted values receive equal partial mass."""
    s=np.asarray(signal,dtype=float).ravel()
    e=np.asarray(error,dtype=float).ravel()
    p,g,r=np.moveaxis(np.asarray(info,dtype=float).reshape(-1,3),1,0)
    assert s.shape==e.shape==p.shape and len(s)>0
    assert np.isfinite(info).all()and np.all((0.<=p)&(p<=1.)&(r>=0.))
    win=e<s
    ranks=rankdata(p)
    cover=e<=r
    gain=ratios(s*s-e*e,s*s+e*e)
    gain=np.where(np.isfinite(gain),gain,0.)
    idx=np.minimum((p*BINS).astype(int),BINS-1)
    bins=np.stack([np.bincount(idx,weights=v,minlength=BINS)
                   for v in (np.ones(len(s)),p,win,cover)],-1)
    ece=abs(bins[:,1]-bins[:,2]).sum()/len(s)
    w=win.mean()
    main=np.array([w,p.mean(),np.mean((p-win)**2),w*(1.-w),auc(win,ranks),
                   corr(rankdata(r),rankdata(e)),cover.mean(),r.mean(),
                   np.mean(e*e)**.5,e.mean(),s.mean(),ece,
                   corr(rankdata(g),rankdata(gain)),g.mean()])
    curve=[]
    for f in RETAIN:
        a=keep_weights(p,f)
        a/=a.sum()
        def mean(q):return (a*q).sum()
        curve.append([f,mean(e*e)**.5,mean(e),mean(s),ratios(mean(e),mean(s)),
                      mean(win),mean(cover)])
    return main,bins,np.array(curve)
