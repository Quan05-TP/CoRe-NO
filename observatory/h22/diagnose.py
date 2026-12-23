"""Historical development checks on exact hidden increments at five depths."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from . import bank as B,offset,shells
from ..h15.source import norm,rms

HIST="070fa25c3361f1bfbafd20ffb678c494825c55c7d9b52b202fed291a0f105c5c"

def load(sim):
    path=sim.parent/"h20diag"/"historical.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=HIST:raise ValueError("dense historical")
    with np.load(path,allow_pickle=False)as f:
        data={k:f[k].copy()for k in f}
    if list(data)!=["Wave-Layer","Wave-Gauss","heating"]:raise ValueError("panels")
    for k,x in B.dev(sim).items():
        if k in data:np.testing.assert_array_equal(data[k][:,B.CENTER],x[:,124:])
    return data

def quadratures(x):
    # Distinguish raw phase, spatial variation, mean and phase transport.
    a=x.reshape(-1,5,100)
    b=a-a.mean(2,keepdims=True)
    return [shells.reduce(v)[-1]for v in (x,b)]

def phase_stats(x,y):
    # Complex correlation retains errors in phase but is insensitive to a
    # constant positive amplitude error. Keep energy and signed skill.
    ab=np.sum(x*y.conj())
    a,b=np.sum(abs(x)**2),np.sum(abs(y)**2)
    den=max(1.e-25,np.sqrt(a*b))
    return [float(t)for t in (ab.real/den,ab.imag/den,a/max(b,1.e-25),
                (2.*ab.real-a)/max(b,1.e-25))]

def increment(x,y):
    info={}
    for tag,a,b in zip(("all","texture"),quadratures(x),quadratures(y)):
        sub=lambda q,i:q[...,i]
        individual=[phase_stats(a[...,i],b[...,i])for i in range(5)]
        def stepwise(q,i,j):
            return q[...,i].conj()*q[...,j]
        pair=[phase_stats(stepwise(a,i,j),stepwise(b,i,j))for i in range(4)for j in range(i+1,5)]
        info[tag]=dict(single=individual,pair=pair)
    tx,ux=shells.split(x)
    ty,uy=shells.split(y)
    info["nest"]=[shells.contrast(tx[:,:,i],ty[:,:,i])for i in range(4)]
    info["increments"]=[shells.contrast(ux[:,i],uy[:,i])for i in range(5)]
    return info

@torch.no_grad()
def historical(m,hist,truth,mode):
    from ..h17 import ascent
    data={}
    for key,(x,y)in hist.items():
        def emit(x):
            z,s=norm(x)
            p=m(z)*s
            if key not in truth:return p,None
            if hasattr(m,"field"):w=m.field(z)
            elif hasattr(m,"read"):w=m.read(z)
            elif isinstance(m,ascent.Flow):w=m.decode(*m.encode(z),len(z))[2]
            else:return p,None
            torch.testing.assert_close(w[:,m.central]*s,p,atol=2.e-5,rtol=.0004)
            return p,w*s
        pieces=[emit(v)for v in x.split(96)]
        a=torch.cat([a for a,f in pieces]).cpu().numpy()
        row=offset.summary(y.numpy(),a)
        if key in truth and pieces[0][1]is not None:
            w=torch.cat([f for a,f in pieces]).cpu().numpy().astype(float)
            row["phase"]=increment(w,truth[key].astype(float))
        data[key]=row
    return data
