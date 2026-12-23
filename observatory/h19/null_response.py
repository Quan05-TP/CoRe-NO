"""Distance to a zero-increment explanation within the admissible law bank.

A constructive noise budget: an admissible state with H b = 0 implies
no action can be guaranteed to improve on Hold. It is sufficient and
can exceed the first radius at which gains become impossible. That
first radius can also be set by a convex mixture across laws.
"""
import json,sys
from pathlib import Path
import numpy as np
from . import separation as S


def closest(A,H,x):
    # Minimize ||A b - x|| over ||b||<=1, H b = 0.
    # Work in the orthogonal null basis, then apply a secular equation
    # for the nearest point on the reachable measurement ellipsoid.
    _,s,v=np.linalg.svd(H,full_matrices=True)
    Z=v[np.sum(s>s.max()*1.e-12):].T
    if not Z.size:return np.zeros((len(x),A.shape[1]))
    u,s,v=np.linalg.svd(A@Z,full_matrices=False)
    if not s.size or s[0]<=0.:return np.zeros((len(x),A.shape[1]))
    k=s>1.e-14*s.max()
    u,s,v=u[:,k],s[k],v[k]
    g=(x@u)*s
    def coordinates(mu):return g/(s*s+mu[:,None])
    a=np.zeros(len(x))
    b=np.linalg.norm(g,axis=1)
    inside=np.linalg.norm(coordinates(a),axis=1)<=1.
    for _ in range(100):
        mid=.5*(a+b)
        large=np.linalg.norm(coordinates(mid),axis=1)>1.
        a,b=np.where(large,mid,a),np.where(large,b,mid)
    beta=coordinates(np.where(inside,0.,b))
    return (beta@v)@Z.T


def noise(x,laws):
    rows=[]
    for A,H in laws:
        v=closest(A,H,x)
        if abs(v@H.T).max()>1.e-11 or np.linalg.norm(v,axis=1).max()>1.+1.e-10:
            raise ValueError("inadmissible")
        rows.append(np.linalg.norm(v@A.T-x,axis=1))
    return np.stack(rows,1)/np.linalg.norm(x,axis=1,keepdims=True)


LEVELS=(1.e-9,1.e-7,1.e-5,1.e-4,.001,.01,.05,.10)


def evaluate():
    out=[]
    for name,kind,step,x,laws in S.examples():
        dist=noise(x,laws)
        low=dist.min(1)
        q=dist.max(1)
        out.append(dict(plan=name,kind=kind,step=step if kind=="thermal"else 1.,n=len(x),
            relative=np.quantile(low,[.1,.5,.9,1.]).tolist(),
            all_relative=np.quantile(q,[.1,.5,.9,1.]).tolist(),
            budgets=[dict(budget=h,any=int((low<=h).sum()),all=int((q<=h).sum()))for h in LEVELS]))
        print(name,kind,step,np.quantile(low,[.1,.5,.9,1.]),[v["any"]for v in out[-1]["budgets"]])
    return out

if __name__=="__main__":
    Path(sys.argv[1]).write_bytes((json.dumps(evaluate(),indent=2,allow_nan=False)+"\n").encode())
