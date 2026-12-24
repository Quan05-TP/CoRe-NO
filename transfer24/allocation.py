"""Source-blind allocation of the shared propagation budget.

The nominal physical units of each possible family are part of the
simulator. A hypothetical mean or positive range can be a shortcut
under these conventions. Retain controls that do not use that shortcut.
"""
from functools import lru_cache
from pathlib import Path
import sys, numpy as np
from . import sets as S, hypotheses as H, mixture as M
B = S.B
FAMILIES = ("stripes","lens","plate","radiant")


def training(root,mode):
    g = {}
    for name in FAMILIES:
        d = S.new(root/"training",name)
        a = d[:,B.geometry(mode)[1]]
        g[name] = np.ascontiguousarray(a)
    return g


def shapes(x):
    if x.ndim!=2:
        raise ValueError("traces")
    d = x-x.mean(1,keepdims=True)
    z = d/d.std(1,keepdims=True).clip(1.e-10)
    v = np.r_[0:8]
    w = z[:,v]-z[:,v+8]
    h = z[:,v]+z[:,v+8]
    def rms(v):
        return np.log(.01+np.sqrt(np.mean(v*v,axis=-1)))
    def corr(y):
        u = y[:,::2]*y[:,1::2]
        return u.mean(1)/(y*y).mean(1).clip(.01)
    return np.column_stack([rms(w),rms(h),corr(h),corr(w),np.mean(z**3,1),
                            np.log(np.mean(z**4,1)+.01)])


def fit(x,level=True):
    x = np.array(x,dtype=float,copy=True)
    f = shapes(x)
    if level:
        v = x.std(1).clip(1.e-8)
        z = x.mean(1)
        f = np.column_stack([f,np.arcsinh(z/v),np.arcsinh(x.min(1)/v),
                             np.log(v),np.arcsinh(z)])
    return f


def metric(x,eps=.018):
    a = np.array(x,dtype=float,copy=True)
    a -= a.mean(1,keepdims=True)
    z = a/a.std(1,keepdims=True).clip(1.e-7)
    p = np.linalg.cholesky(z.T@z/len(z)+eps*np.eye(z.shape[1]))
    return np.linalg.inv(p).T,np.log(np.diag(p)).sum()


def evaluate(x,model):
    b,r = model
    z = x.astype(float)-x.mean(1,dtype=float,keepdims=True)
    z /= z.std(1,keepdims=True).clip(1.e-7)
    return -r-.5*z.shape[1]*np.log(((z@b)**2).mean(1).clip(1.e-10))


def assembly(x,data,level=True):
    vec = []
    u = fit(x,level)
    for name in FAMILIES:
        a = data[name][:,:x.shape[1]]
        s = fit(a,level)
        mu = s.mean(0)
        cov = np.cov(s.T)+np.eye(s.shape[1])*.015
        r = np.linalg.cholesky(cov)
        q = (u-mu)@np.linalg.inv(r).T
        # Robust Student-like profile for shape mismatch.
        nu = 6.
        v = -.5*(nu+q.shape[1])*np.log1p((q*q).sum(1)/nu)-np.log(np.diag(r)).sum()
        p = evaluate(x,metric(a))
        vec.append(v+.42*p)
    return np.column_stack(vec)


def choice(pilot,data,level=True):
    if pilot.shape!=(len(pilot),16):
        raise ValueError("only the first sixteen permitted")
    h = assembly(pilot,data,level)
    wave = np.logaddexp.reduce(h[:,[0,1,3]],axis=1)
    score = h[:,2]-wave
    return (score>0.).astype(int),score


def plan(x,data):
    if x.shape!=(len(x),75) or not np.isfinite(x).all():
        raise ValueError("75 finite samples")
    scores = assembly(x,data)
    blind = assembly(x,data,False)
    # The fast thermal shortcut is shared across methods. A profile
    # with any ambiguity receives both numerical hypotheses.
    margin = scores[:,2]-np.maximum.reduce(scores[:,[0,1,3]],axis=1)
    near = (x.mean(1)>.16)&(x.mean(1)<1.1)&(x.min(1)>-.05)
    plate = near&(margin>3.)
    prior = H.prior(x,{k:data[k]for k in FAMILIES[:2]})
    return dict(scores=scores,neutral=blind,thermal=plate,prior=prior)


def dev(root,work,mode):
    from . import groups as G, legacy as L
    bank = training(root,mode)
    d = {k:B.select(S.new(root/"training",k,"dev"),mode) for k in FAMILIES}
    h = G.history(work/"h20",mode)
    d.update({k:h[k]for k in (*B.HISTORY[:2],"heating")})
    d["legacy"] = L.history(work)[0][:,B.geometry(mode)[1]]
    for name,a in d.items():
        x = a[:,:75]
        g = plan(x,bank)
        i,_ = choice(x[:,:16],bank,True)
        j,_ = choice(x[:,:16],bank,False)
        def hist(k):
            return np.bincount(g[k].argmax(1),minlength=4)
        print(mode,name,len(x),g["thermal"].sum(),hist("scores"),hist("neutral"),i.sum(),j.sum(),flush=True)


if __name__=="__main__":
    dev(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
