"""Cross-fitted spatial log calibration plus a pooled transport of increments.

Only the training sources can contribute labels. The two public directions
are a successive approximation difference and a fine-band correction.
The compatibility weight derives from the additive decomposition error.
"""
import numpy as np

from . import loggain


def terms(data):
    f=data["f"].astype("f8")
    a,b,c,_,lo,hi=np.moveaxis(f,-1,0)
    d=a-b
    h=hi-c
    w=data["w"][:,:,None].astype("f8")
    energy=lambda t:(w*t*t).sum(1,keepdims=True)
    e=energy(d)+energy(h)
    # Reliability vanishes continuously as the packet ceases to be additive.
    trust=e/(e+100.*energy(lo+hi-b-c)+1.e-30)
    ext=data.get("context")
    if ext is None:
        ext=np.stack((d,h,d,h,abs(d),abs(h),abs(d),abs(h)),axis=-1)
    m,n,j,k,s,t,u,v=np.moveaxis(ext.astype("f8"),-1,0)
    x=np.stack((d,h,m-d,n-h,j-d,k-h),axis=-1)
    scale=np.sqrt(e+.01*energy(b-c)+1.e-30)
    z=np.stack((s,t,u,v,d,h),-1)
    z=np.arcsinh(z/scale[...,None])
    return x,z,scale,trust


def train(parts,arm,seed):
    state={"arm":arm}
    if arm in ("Transport","LogGain","LocalKernel","Band","Unrestricted","Bootstrap"):
        state["anchor"]=loggain.fit(parts)
    if arm in ("LogGain","Fixed","FixedTwo"):
        return state
    rng=np.random.default_rng(seed)
    rows=[]
    for p in parts:
        x,z,s,g=terms(p)
        q=p["q"]
        inner=np.minimum(q,1.-q).min(2)>.20
        w=inner[:,:,None]*p["w"][:,:,None]*g**2
        if arm=="Unrestricted":
            w=p["w"][:,:,None]*g**2
        if arm=="Bootstrap":
            w=w*rng.exponential(size=(len(q),1,1))
        y=p["y"]-p["f"][...,0]
        mask=w>1.e-10
        if mask.any():
            rows.append(((x/s[...,None])[mask],z[mask],(y/s)[mask],w[mask]))
    if not rows:
        state["beta"]=None
        return state
    x,z,y,w=(np.concatenate(v) for v in zip(*rows))
    if arm=="LocalKernel":
        state["centers"]=z[rng.choice(len(z),48,p=w/w.sum())]
    x=design(x,z,state)
    w=w/w.sum()
    v=w
    eye=np.eye(x.shape[1])
    for _ in range(4):
        xt=x.T*v
        beta=np.linalg.solve(xt@x+1.e-4*eye,xt@y)
        v=w/np.hypot(1.,(x@beta-y)/.3)
    state["beta"]=beta
    return state


def design(x,z,state):
    if state["arm"]=="Band":
        return x[:,:2]
    if "centers" not in state:
        return x
    from scipy.spatial.distance import cdist
    kernel=np.exp(-cdist(z,state["centers"],"sqeuclidean")/2.)
    return np.column_stack((x,(kernel[:,:,None]*x[:,None,:]).reshape(len(x),-1)))


def predict(state,p):
    if "y" in p:
        raise ValueError("prediction requires an unlabeled input")
    x,z,_,gate=terms(p)
    a=p["f"][...,0]
    base=loggain.predict(state["anchor"],p) if "anchor" in state else a
    arm=state["arm"]
    if arm=="LogGain":
        return base
    if arm in ("Fixed","FixedTwo"):
        corr=.4*x[...,0]+(.25*x[...,1] if arm=="FixedTwo" else 0.)
    elif state["beta"] is None:
        return base
    else:
        X=design(x.reshape(-1,6),z.reshape(-1,6),state)
        corr=(X@state["beta"]).reshape(a.shape)
    return (base+gate*(a-base+corr)).astype("f4")
