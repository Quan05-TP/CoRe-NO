"""Post-freeze diagnostic on simulations. Oracle actions use y and are never forecasts."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from .localread import SEEDS,collapse,rms,hold_ratio,G,ACTIONS


def l2(x):return np.linalg.norm(x,axis=-1)
def ratio(a,b):return np.divide(a,b,out=np.zeros_like(a),where=b>0.)


def profile(v,y,parts):
    n=l2(v)
    m=l2(y)
    prod=(v*y).sum(-1)
    dot=ratio(prod,n)
    # Pointwise radius on the best of the positive ray and the signed line.
    radius=np.sqrt(np.maximum(m*m-np.maximum(dot,0.)**2,0.))
    line=np.sqrt(np.maximum(m*m-dot**2,0.))
    cur=l2(v-y)
    # Cross-grid rescaling in heat, cross-medium split in sound. This is
    # an optimistic diagnostic, not a new matched training experiment.
    coeff=np.ones_like(m)
    for flag in [False,True]:
        sel=parts==flag
        def value(z):return l2(v[~sel]*z-y[~sel]).mean()
        opt=minimize_scalar(value,bounds=(0.,4.),method="bounded")
        coeff[sel]=opt.x
    shrink=l2(v*coeff[:,None]-y)
    def gain(a):return hold_ratio(a,m)
    wrong=prod<=0.
    exceed=(prod>0.)&(n>2*dot)
    return dict(skill=gain(cur),direction=gain(radius),signed=gain(line),
         calibrated=gain(shrink),gainLow=coeff.min(),gainHigh=coeff.max(),
         active=(n>0.).mean(),fractionAligned=(prod>0.).mean(),benefit=(cur<m).mean(),
         cos=ratio(dot,m).mean(),mag=n.mean()/m.mean(),riskOpposed=100.*np.sum((cur-m)*wrong)/np.sum(m),
         riskExcess=100.*np.sum((cur-m)*exceed)/np.sum(m),
         taken=100.*np.maximum(m-cur,0.).sum()/np.sum(m))


def review(directory,out):
    with np.load(directory/"targets.npz")as z:
        y=z["y"].astype(float)
        g,w,k=(z[j]for j in ("group","wide","band"))
    rows=[]
    for seed in SEEDS:
        vals=collapse(directory,seed,"DynamicCouple")
        for name,mask,parts in [("heat",w>=2,w==2),("sound",w<2,(g%2)==0)]:
            for j,key in enumerate(("network",*ACTIONS)):
                r=profile(vals[mask,j],y[mask],parts[mask])
                assert r["direction"]+1.e-8>=max(r["calibrated"],r["skill"])
                assert r["signed"]+1.e-8>=r["direction"]
                assert abs(r["taken"]-r["riskOpposed"]-r["riskExcess"]-r["skill"])<1.e-8
                rows.append(dict(panel=name,seed=seed,method=key,**r))
    G.table(out/"local_geometry.csv",rows)


if __name__=="__main__":
    review(*map(Path,sys.argv[1:]))
