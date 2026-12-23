"""Equal-cost groupwise sensor selection for the separate repeated-start panel.

Every action measures one Fourier coefficient once. The same rule
receives the initial scalar spectrum and no other group metadata. Scoring
is across groups. Do not mix group means into deployed features.
"""
from pathlib import Path
import numpy as np
from . import grouped as G
from ..h15.ranges import read,sha

D=G.N*len(G.MEASURE)
Q=G.N*len(G.FUTURE)


def rows(root,record,k,mode="fit"):
    data=[]
    for r in record["records"][k][mode]:
        f=root/("queries" if mode=="blind"else "fit")/k/f"{r['gid']:04d}.npz"
        if sha(f.read_bytes())!=r["input"]:raise ValueError(f)
        a=read(f)
        if set(a)!=({"initial","x"}if mode=="blind"else {"initial","x","y"}):
            raise ValueError("reader schema")
        data.append(a)
    state=np.stack([u["initial"]for u in data]).astype("f8")/G.UNITS
    obs=np.stack([u["x"]for u in data]).astype("f8").reshape(len(state),-1,D)
    target=None
    if mode=="fit":target=np.stack([u["y"]for u in data]).astype("f8").reshape(len(state),-1,Q)
    return state,obs,target


def residuals(s,x,y):
    a=x-np.tile(s,(1,len(G.MEASURE)))[:,None]
    b=y-np.tile(s,(1,len(G.FUTURE)))[:,None]
    return a,b

def gram(x,y):
    a=x.reshape(-1,x.shape[-1])
    b=y.reshape(-1,y.shape[-1])
    return a.T@b/len(a)


def conditional(x,y,shrink=.015):
    # Train-only contrast to estimate the unresolvable component
    # for an initial-only observer, averaged over source groups.
    a,b=(u-u.mean(1,keepdims=True)for u in (x,y))
    A=gram(a,a)
    B=gram(a,b)
    V=np.mean(b*b,(0,1))
    ridge=max(1.e-20,np.trace(A)*shrink/len(A))
    return A+np.eye(len(A))*ridge,B,V


def path(A,B,k,method="Trace",restricted=None):
    """Greedy reduction in weighted squared prediction error by rank-one updates."""
    a=A.copy()
    b=B.copy()
    mask=np.ones(len(a),bool)
    if restricted is not None:
        mask[:]=False
        mask[restricted]=True
    if mask.sum()<k:raise ValueError("too few allowed actions")
    out=[]
    gains=[]
    for i in range(k):
        noise=a.diagonal().clip(min=1.e-22)
        gain=np.einsum("ij,ij->i",b,b)/noise
        if method=="Trace":score=gain
        elif method=="Magnitude":score=noise
        elif method=="Joint":score=(gain*noise)**.5
        elif method=="Static":score=np.einsum("ij,ij->i",B,B)/A.diagonal().clip(min=1.e-22)
        else:raise ValueError(method)
        j=int(np.argmax(np.where(mask,score,-np.inf)))
        if not mask[j]:raise ValueError("duplicate action")
        v=a[:,j].copy()/noise[j]
        b-=np.outer(v,b[j])
        a-=np.outer(v,a[j])
        out.append(j)
        gains.append(gain[j])
        mask[j]=False
    return np.array(out),np.array(gains)
