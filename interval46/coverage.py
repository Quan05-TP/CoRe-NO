"""Maximize replication of required signed spatial displacements."""
import numpy as np
from .windows import points,CORE,ALL


def lag(from_,to):
    v=np.array(to)[:,None]-np.array(from_)[None]
    return (v[...,0]+13)*27+v[...,1]+13


def coverage(v):
    a=lag(v,v)
    c=lag(v,CORE)
    w=np.bincount(a.ravel(),minlength=729)[c]
    return w


def design(seed=46713,budget=60000):
    r=np.random.default_rng(seed)
    p=np.array(ALL)
    a=lag(p,p)
    c=lag(p,CORE)
    cur=np.array([ALL.index(q)for q in points("Even")])
    def score(j):
        w=np.bincount(a[j[:,None],j].ravel(),minlength=729)[c[:,j]]
        # Cover as many queries as possible, then favor redundancy.
        return float((w>0).sum()+.04*(w>1).sum()+.008*np.sqrt(w).sum())
    best=cur
    x=record=score(cur)
    pool=np.array(sorted(set(range(len(p)))-set(cur)))
    for i in range(budget):
        j,k=r.integers(25),r.integers(len(pool))
        alt=cur.copy()
        alt[j]=pool[k]
        z=score(alt)
        scale=9.*.002**((i%(budget//4))/(budget//4))
        if z>x+scale*np.log(r.random()):
            pool[k]=cur[j]
            x=z
            cur=alt
            if x>record:record=x;best=cur
    return sorted(ALL[i]for i in best)


if __name__=="__main__":
    v=design()
    print(v)
    for w in [points(k)for k in ("Cross","Ring","Even")]+[v]:
        a=coverage(w)
        print(np.mean(a>0),np.mean(a>1),a.mean(),a.min(),a.max())
