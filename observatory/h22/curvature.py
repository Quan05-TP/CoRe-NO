"""Distributional gain estimates on selected axes from bounded variables only.

All coordinates use the RMS inner product. Tilt the conditional law by
the *remainder* weight instead of response norm. This is important for
very small or highly ambiguous motions.
"""
import numpy as np
from ..h21 import calibrate
from ..h20 import utility as U
from . import radau

OPTIONS=("whole","level","texture","half","more","reverse","contra","cross")
COLS=("base","mass","first","second","simple_lo","simple_hi","jensen_lo","secant_hi",
      "low","high","direct","chance")
def actions(a):
    b=np.broadcast_to(a.mean(-1,keepdims=True),a.shape)
    c=a-b
    return np.stack((a,b,c,.5*a,1.5*a,-a,b-c,c-b),1)

def labels(y,v):
    y=np.asarray(y,dtype="f8")[:,None]
    v=np.asarray(v,dtype="f8")
    if not np.isfinite(y).all()or not np.isfinite(v).all():raise ValueError("field")
    t=U.rms(y)
    r=U.rms(v)
    D=np.hypot(r,t).clip(1.e-30)
    u=v/r.clip(1.e-30)[...,None]
    h=(u*(y/D[...,None])).mean(-1)
    b=h-r/(D+t)
    z=2.*(r/D)*h
    q=h*z
    gain=2.*h*D/(t+U.rms(y-v)).clip(1.e-30)-r/(t+U.rms(y-v)).clip(1.e-30)
    return np.stack([b,q,q*z,q*z*z,gain,(gain>0).astype(float)],-1)

def phi(z):
    return 1./(1.+np.sqrt((1.-np.asarray(z)).clip(0.)))**2

def bounds(val):
    b,q,x,y,g,p=val.transpose(2,0,1)
    q=q.clip(0.,4./np.sqrt(27.))
    b=b.clip(-np.sqrt(2.),1.)
    m=np.divide(x,q,where=q>0,out=np.zeros_like(q)).clip(-1.,1.)
    s=np.divide(y,q,where=q>0,out=np.zeros_like(q)).clip(m*m,1.)
    high,low=radau.gauss_bounds(m,s)
    def rule(endpoint,z):
        _,j,w=z
        return (1.-w)*phi(endpoint)+w*phi(j)
    values=[phi(-1.),phi(1.),phi(m),.5*((1.-m)*phi(-1.)+(1.+m)*phi(1.)),
            rule(-1.,low),rule(1.,high)]
    # All are plug-in estimates. A joint inconsistency with [-1,1]
    # is a useful indicator of moment misspecification.
    limits=[b+q*k for k in values]
    return np.stack([b,q,m,s,*limits,g.clip(-1.,1.),p.clip(0.,1.)],-1)

def fit(d,cal,u,pred):
    x=np.vstack([x.cpu().numpy()for x,y in d["cal"]])
    y=np.vstack([y.cpu().numpy()for x,y in d["cal"]])
    w=U.weights([len(x)for x,y in d["cal"]])
    feats=calibrate.predictor
    a=actions(cal.astype("f8"))
    m=U.LeastSquares(feats(x,cal),labels(y,a).reshape(len(y),-1),w,
                     reg=.15,hidden=128,seed=1963211)
    v=m.predict(feats(u,pred)).reshape(len(u),len(OPTIONS),-1)
    est=bounds(v)
    est[U.rms(actions(pred.astype("f8")))<1.e-25]=0.
    return est.astype("f4")
