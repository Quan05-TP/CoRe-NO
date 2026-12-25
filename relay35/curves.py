"""Choose the conditional spatial median in an observable two-direction cone."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from reach33.value import summary,cos
from aperture32.gaussian import rms
from . import guard

CANDIDATES=np.asarray([(0.,0.)]+[(r*(1.-b),r*b)
                        for r in (.125,.25,.5,.75,1.,1.125,1.25)
                        for b in (0.,.25,.5,.75,1.)])


def features(x,a,b):
    f,t=summary(x,b)
    g,_=summary(x,a)
    xy=guard.addresses().astype(int)
    coord={tuple(v):k for k,v in enumerate(xy)}
    ang=[]
    x=x.astype(float)
    z=x-x.mean(1,keepdims=True)
    # Eliminate the latent channel offset. Distinguish a smooth
    # small change from an oscillatory one of the same RMS norm.
    for n in (1,2,3):
        h,v,u=np.array([(k,coord[r,c,s-n],coord[r,c,s-2*n])
                for k,(r,c,s)in enumerate(xy)
                if (r,c,s-n)in coord and (r,c,s-2*n)in coord] or [(0,0,0)]).T
        if len(h)<2:continue
        d=x[:,h]-x[:,v]
        e=x[:,v]-x[:,u]
        ang.extend([cos(d,e),rms(d-e)/t])
    # Normal vs transverse variation at constant lag in the two
    # measured layers. No orientation flag is available.
    for dr,dc in ((1,0),(0,1)):
        h,k=np.array([(k,coord[r+dr,c+dc,s])for k,(r,c,s)in enumerate(xy)
                     if (r+dr,c+dc,s)in coord]).T
        a0=z[:,h]
        b0=z[:,k]
        ang.extend([cos(a0,b0),rms(a0-b0)/rms(z).clip(1.e-20)])
    m=np.maximum(rms(a),rms(b)).clip(1.e-30)
    h=np.column_stack([f,g[:,-8:],*ang,cos(a,b),rms(a-b)/m,
                         np.minimum(rms(a),rms(b))/m,rms(a)/m]).clip(-50.,50.)
    assert np.isfinite(h).all()
    return h


def choices(a,b,pairs=CANDIDATES):
    return pairs[None,:,0:1]*a[:,None]+pairs[None,:,1:]*b[:,None]


def labels(y,a,b):
    cand=choices(a,b)
    v=rms(y[:,None])-rms(y[:,None]-cand)
    scale=np.maximum(rms(a),rms(b)).clip(1.e-30)
    target=(v/scale[:,None]).clip(-1.25,1.25)
    return target,(v>0.).astype(float)


def train(x,y,a,b,seed=350129,trees=32,leaf=64):
    f=features(x,a,b)
    v,c=labels(y,a,b)
    model=ExtraTreesRegressor(n_estimators=trees,n_jobs=1,max_features=.52,
                      max_depth=15,min_samples_leaf=leaf,random_state=seed)
    t=np.column_stack([v,c*.10])
    model.fit(f,t)
    return model,c.mean(0)


def forecast(model,base,x,a,b):
    v,h=np.split(model.predict(features(x,a,b)),2,axis=1)
    q=h*10.
    i=np.arange(len(x))
    sel=v.argmax(1)
    pair=CANDIDATES[sel]
    p=a*pair[:,:1]+b*pair[:,1:]
    raw=np.flatnonzero((CANDIDATES==[0.,1.]).all(1))[0]
    score=np.column_stack([v[i,sel],q[i,sel],base[sel],*pair.T,
                          v[:,raw],q[:,raw],np.full(len(i),base[raw])])
    assert np.isfinite(score).all()
    return p,score
