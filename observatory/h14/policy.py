"""Acquire using held-out losses of the actual deployed response reader."""
import numpy as np
from . import laws,menu,propagation
from observatory.h13 import policy as previous

def rms(a):
    return np.sqrt(np.mean(a*a,axis=-1))

def signature(pilot):
    z=pilot-pilot.mean(1,keepdims=True)
    z/=rms(z)[:,None].clip(1.e-8)
    _,f=propagation.predict(z)
    a=z.reshape(-1,5,10)
    v=np.diff(a,axis=1)
    e=np.sqrt((v*v).mean(1))
    # How the pilot's last increments are distributed around the blind patch.
    shape=e/rms(e)[:,None].clip(1.e-8)
    return np.column_stack((np.arcsinh(f[:,:18]),.35*shape))

class Policy:
    def __init__(self,pilot,y,p,p0):
        # p [n,54,16] uses frozen weights on the independent source split.
        if p.shape!=(len(y),len(menu.PLANS),16) or p0.shape!=y.shape:
            raise ValueError("counterfactual dimensions")
        self.x=signature(pilot)
        gain=rms(y-p0)[:,None]-rms(y[:,None]-p)
        self.delta=gain/(rms(y)[:,None]+.03*rms(pilot-pilot.mean(1,keepdims=True))[:,None]).clip(1.e-8)
        if not np.isfinite(self.delta).all():
            raise ValueError("loss contrasts")
        self.fixed=int(gain.mean(0).argmax())

    def evaluate(self,pilot):
        d=((signature(pilot)[:,None]-self.x)**2).sum(-1)
        # Partial pooling across shared sites, spans and measured fields.
        a=np.asarray(menu.ACTIONS)
        smooth=np.eye(len(a))*.55
        for j in range(3):
            same=(a[:,None,j]==a[None,:,j])
            smooth+=.15*same/same.sum(0)
        weight=np.exp(-d/2.)+.02
        weight/=weight.sum(1,keepdims=True)
        expected=weight@self.delta@smooth
        return expected

    def choose(self,pilot,prior,old):
        r=self.evaluate(pilot)
        s,t,c=np.asarray(menu.ACTIONS).T
        out=[]
        for name in menu.POLICIES:
            if name=="Fixed":
                k=np.full(len(r),self.fixed)
            elif name=="Physics":
                k=prior.argmax(1)
            elif name=="Farthest":
                k=np.zeros(len(r),dtype=int)
            elif name=="Random":
                k=np.random.default_rng(1181).integers(len(s),size=len(r))
            elif name=="H13":
                k=old
            else:
                valid=dict(Short=t==0,Scalar=c==0,NoSpace=s==0,Recent=t<2,Active=s>=0)[name]
                k=np.where(valid,r,-np.inf).argmax(1)
            out.append(k)
        return np.stack(out),r

def reference(first,train):
    # Strict replay of the H13 active policy on its original 48 actions.
    c={k:v[:48] if k!="first" else v for k,v in train.items()}
    return previous.fit(c).decide(first,"Active")
