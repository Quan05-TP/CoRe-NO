"""Scale-aware, signed propagation diagnostics, estimated on held-out sources.

These diagnostics do not change the raw point forecast. A single predictor
emits both the quadrature-sensitive response and, using a separate split,
the predicted chance that a given signed mode is useful. A confidence model
alone cannot prove that the latent equations are identifiable.
"""
import numpy as np
import torch
from . import laws
from .source import rms

def bands():
    j,k=np.indices((4,4)).reshape(2,-1)
    return {"mean":j+k==0,"large":(j+k>0)&(j+k<=2),
            "middle":(j+k>=3)&(j+k<=4),"fine":j+k>=5}

def waves(grid=4):
    """Complex 2D DFT of a real patch, excluding DC and Nyquist-only bins."""
    x=np.arange(grid)*2*np.pi/grid
    i,j=np.indices([grid]*2).reshape(2,-1)
    basis=np.exp(-1j*(np.outer(i,x[i])+np.outer(j,x[j])))/grid
    # Keep one member of each non-real conjugate pair.
    sel=i*grid+j<((-i)%grid)*grid+(-j)%grid
    return basis[sel].T

def coherent(x,y):
    xx=np.sum(abs(x)**2)
    yy=np.sum(abs(y)**2)
    dot=(x.conj()*y).real.sum()
    return float(dot/max(1.e-24,np.sqrt(xx*yy)))

def signed_metrics(prediction,truth):
    y=np.broadcast_to(np.asarray(truth,dtype="f8"),prediction.shape)
    p=np.asarray(prediction,dtype="f8")
    hold=np.sqrt(np.mean(y*y,-1))
    err=np.sqrt(np.mean((y-p)**2,-1))
    eps=1.e-18
    delta=100*(1-err.mean()/max(eps,hold.mean()))
    z=waves()
    a,b=p@z,y@z
    phase=np.angle(a*b.conj())
    # Zero amplitude gives zero weight. No oracle phase correction.
    mass=np.abs(a*b)
    area=max(eps,mass.sum())
    rmse_ratio=float(np.linalg.norm(p)/max(eps,np.linalg.norm(y)))
    d=dict(gain=float(delta),rmse=float(err.mean()),hold=float(hold.mean()),
           alignment=coherent(p,y),amplitude=rmse_ratio,coherence=coherent(a,b),
           phase_mass=float(mass.mean()),phase_cos=float((mass*np.cos(phase)).sum()/area),
           mean_angle=float(np.rad2deg((mass*abs(phase)).sum()/area)) if mass.sum()>eps else None,
           positive=float((err<hold).mean()))
    U=laws.dct().double().numpy()
    proj=p@U
    dest=y@U
    energy=(dest**2).sum()
    gain=2*proj*dest-proj**2
    for name,index in bands().items():
        u=dest[...,index]
        v=proj[...,index]
        d[name+"_alignment"]=coherent(v,u)
        d[name+"_rel"]=float(100*gain[...,index].sum()/max(eps,(u**2).sum()))
        d[name+"_share"]=float(100*(u*u).sum()/max(eps,energy))
        d[name+"_net"]=float(100*gain[...,index].sum()/max(eps,energy))
    return d

def auc(prob,truth):
    from scipy.stats import rankdata
    p=prob.ravel()
    y=truth.ravel().astype(bool)
    # Platform NumPy int may be int32 (Win64). Rank sums of 100k entries
    # already exceed 2^31. Use Python integers for both combinatorial terms.
    n=int(y.sum())
    if not 0<n<len(p):return None
    return float((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(p)-n)))

def classify(pred,prob,y,prior=None):
    """Brier vs constant 1/2, source per-mode rate and empirically fitted
    per-mode oracle constant (a descriptive, deliberately hard check).
    """
    U=laws.dct().double().numpy()
    a=pred@U
    b=np.broadcast_to(y@U,a.shape)
    event=2*a*b-a*a>0.
    mean=event.mean(axis=-2,keepdims=True)
    mass=2*a*b-a*a
    raw=np.mean((a-b)**2,-1)**.5
    hold=np.mean(b*b,-1)**.5
    def brier(x):return float(np.mean((event-x)**2))
    def score(mask):
        err=(np.mean((np.where(mask,a,0.)-b)**2,-1)**.5).mean()
        return dict(coverage=float(mask.mean()),risk=float(err),
             vs_hold=float(100*(1-err/hold.mean())) if hold.mean()>0. else None,
             vs_raw=float(100*(1-err/raw.mean())) if raw.mean()>0. else None,
             observed=float(event[mask].mean())if mask.any()else None,
             energy=float(mass[mask].sum()/max(1.e-18,(b*b).sum())*100))
    base=score(prob>=.5)
    target=score(np.ones_like(prob,bool))
    precision=score(prob>=.7)
    curves=[]
    for th in (.0,.2,.3,.4,.5,.55,.6,.65,.7,.75,.8,.9):curves.append(dict(cut=th,**score(prob>=th)))
    bins=[]
    for j in range(10):
        m=(prob>=j/10.)&(prob<((j+1)/10.)if j<9 else prob<=1.)
        if m.any():
            bins.append(dict(bin=j,n=int(m.sum()),p=float(prob[m].mean()),actual=float(event[m].mean())))
    data=dict(brier=brier(prob),half=brier(.5),oracle_constant=brier(mean),
              positive=float(event.mean()),predicted=float(prob.mean()),auc=auc(prob,event),
              ece=sum(r["n"]*abs(r["p"]-r["actual"]) for r in bins)/event.size,
              bins=bins,raw=target,decision=base,cautious=precision,thresholds=curves)
    if prior is not None:data["source_constant"]=brier(prior)
    return data
