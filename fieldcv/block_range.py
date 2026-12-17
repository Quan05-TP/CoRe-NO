"""Sensitivity to extrapolation past the observed output and geometry ranges."""
from time import perf_counter
import numpy as np
from .block_bridge import bank, mix, basis

ARMS=('object_raw','distance_raw','object_bounded','distance_bounded','overlap')


def fit(s,z,sites,axis):
    if 'y' in z:raise ValueError('forbidden target labels')
    start=perf_counter()
    X,Z=basis(s,z,sites)
    w=s['w']
    y=np.where(w[...,None]>0,s['y'],0.).astype(float)
    q=np.where(z['w'][...,None]>0,z['q'],0.)
    cv,ev,gap,ids,query_gap=bank(X,Z,s['q'],q,w,y,axis)
    valid=z['w'].ravel()>0
    held=query_gap[valid]
    lo,hi=y[w>0].min(0),y[w>0].max(0)
    cut=np.quantile(gap,.95)
    overlap=float((held<=cut).mean())
    common=perf_counter()-start
    for arm in ARMS:
        t=perf_counter()
        hist=np.quantile(held,[.1,.3,.5,.7,.9])
        r=np.log(.025+gap[:,:,None])-np.log(.025+hist)
        weight=.12+np.exp(-.5*(r/.7)**2).mean(2)
        obj=np.zeros_like(weight)
        obj[0]=1.
        if arm.startswith('object'):weight=obj
        if arm=='overlap':
            # Below the range of comparable folds the region correction
            # reverts toward the leave-object-out risk.
            weight=overlap*weight/weight.sum()+(1.-overlap)*obj/obj.sum()
        raw=mix(cv,ev,w,y,ids,weight)
        bounded=np.clip(raw,lo,hi)
        pred=raw if arm.endswith('_raw') else bounded
        dt=perf_counter()-t
        yield arm,pred.reshape(*q.shape[:2],-1),dict(
            common=common,seconds=common+dt,exclusive=dt,bands=len(gap)-1,
            atoms=len(cv),steps=320,coverage=overlap,
            outside=float((raw[valid]!=bounded[valid]).mean()),
            max_excess=float(np.max(abs(raw[valid]-bounded[valid])/y[w>0].std(0).clip(1.e-7))))
