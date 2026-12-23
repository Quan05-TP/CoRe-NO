"""Select a 59-reading extension. First 16 readings only."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..h20 import utility as U,stream as S,packets as P,pilots

def scores(out):
    a,sizes=pilots.arrays(out,"design")
    f=U.features(a,np.arange(S.PILOT))
    names=sorted(f"{name}.{g}.8192.{seed}" for seed in (422173,745403)
                 for name in ("direct","phase","rigid")for g in (4,8))
    order=[0,9]
    for i,name in enumerate(S.PLANS):
        if not np.array_equal(np.sort(P.patterns()[order[i]]),np.sort(S.IDS[name])):
            raise ValueError("action")
    gain=[]
    h=sha256()
    for key in names:
        with np.load(out/"menu"/(key+".npz"))as data:
            val=data["design"][:,order,:].copy()
        if val.shape!=(len(f),2,16)or not np.isfinite(val).all():raise ValueError(key)
        h.update(key.encode())
        h.update(val.tobytes())
        y=a[:,S.N:]
        err=U.rms(y[:,None]-val)
        delta=err[:,0]-err[:,1]
        den=.25*a[:,:S.PILOT].std(1)+U.rms(y)+1.e-8
        gain.append(np.clip(delta/den,-2.,2.))
    return f,np.mean(gain,0)[:,None],U.weights(sizes),h.hexdigest()

def fit(out):
    x,y,w,pin=scores(out)
    if pin!=PIN:raise ValueError("probe")
    return U.LeastSquares(x,y,w,reg=.3,hidden=128,seed=481197)

def predict(m,pilot):
    if pilot.shape!=(len(pilot),S.PILOT)or not np.isfinite(pilot).all():
        raise ValueError("only 16 pilot readings")
    s=m.predict(U.features(pilot,np.arange(S.PILOT)))[:,0]
    if not np.isfinite(s).all():raise ValueError("score")
    return (s>0).astype(int),s

def acquire(m,x):
    live=S.Stream(x)
    v=np.column_stack([live.step(i)for i in range(S.PILOT)])
    choice,gain=predict(m,v)
    idx=np.stack(list(S.IDS.values()))[choice]
    more=np.column_stack([live.step(i)for i in idx[:,S.PILOT:].T])
    if not np.array_equal(live.receipt(),idx):raise ValueError("receipt")
    return choice,gain,np.column_stack([v,more]),idx


PIN="2cb2f4f90818dcac0a234fae02cbc693ca5a67cf643f894fd840074800ac4623"
