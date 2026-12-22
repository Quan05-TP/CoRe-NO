"""Predict intervention utility from pilots using paired source outcomes."""
import numpy as np
from . import menu,laws

def utility(y,p):
    # y [N,16], p [N,K,16]. Units match per trajectory.
    rms=lambda a: np.sqrt(np.mean(a*a,axis=-1))
    r=rms(y)[:,None]
    return ((r-rms(p-y[:,None]))/r.clip(1.e-9)).clip(-1.,1.)


def aggregate(p):
    # Scale-free conditional model averaging using measurement evidence.
    return (p[...,0]*.60+p[...,1]*.25+p[...,2]*.15)@laws.ROT.T


def norm(z):
    return (z-z.mean(1,keepdims=True))/np.std(z,axis=1,keepdims=True).clip(1.e-8)


class Policy:
    def __init__(self,pilot,reward):
        self.x,self.g=laws.pilot_features(pilot)
        # Per-source-pilot contrasts remove shared trajectory difficulty.
        self.contrast=reward-reward.mean(1,keepdims=True)
        self.fixed=int(reward.mean(0).argmax())
        self.ref=norm(self.g)
        self.target=norm(self.contrast)
        self.scale=np.sqrt(np.mean(self.contrast**2,axis=1)).clip(1.e-4)

    def predict(self,pilot,omit=None):
        z,info=laws.pilot_features(pilot)
        gap=((z[:,None]-self.x)**2).sum(-1)
        w=np.exp(-gap/.45)
        if omit is not None:
            w[np.arange(len(w)),omit]=0.
        # Local residual correction for the analytic acquisition score.
        # Under low support the outcome-based adjustment tends to zero.
        w/=w.sum(1,keepdims=True)+2.
        correction=w@(self.target-self.ref)
        score=norm(info)+correction
        return score,info

    def decide(self,pilot,method,omit=None):
        if method=="Random":
            return np.random.default_rng(1181).integers(len(menu.PLANS),size=len(pilot))
        if method=="Fixed":
            return np.full(len(pilot),self.fixed)
        if method=="Farthest":
            return np.zeros(len(pilot),dtype=int)
        score,info=self.predict(pilot,omit)
        if method=="Physics":
            return info.argmax(1)
        s,t,c=np.asarray(menu.ACTIONS).T
        valid={"Short":t==0,"Scalar":c==0,"NoSpace":s==0,
               "Active":np.ones(len(s),dtype=bool)}[method]
        return np.where(valid,score,-np.inf).argmax(1)


def fit(train):
    p=aggregate(train["feat"][...,:7]).transpose(1,0,2)
    p=p*train["sd"].transpose(1,0,2)
    y=train["y"][0]*train["sd"][0]
    return Policy(train["first"],utility(y,p))
