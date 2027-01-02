"""A pooled low-rank correction from exactly the same intervention pairs.

Use PCA on the structured subset, with no per-family clustering. The same
unrestricted solution, score and separate transfer correction are available.
"""
from pathlib import Path
import sys,torch
from orbit550 import Orbit,observed_pair,normalize,scatter,describe,fixture
from closure import Precision,subspace
from profile546 import precise
from evidence551 import execute

def estimate(src,aug):
    v=[observed_pair(y,x)for x,y in zip(src.split(192),aug.split(192))]
    t,g,r=[torch.cat(p)for p in zip(*v)]
    mask=(r<.002)&(t.norm(dim=1)>.05)&(g.norm(dim=1)>.005)
    a,b=normalize(t[mask].double()),normalize(g[mask].double())
    d,U=scatter(torch.cat([a,b]))
    rank=int((d>1.75*d[-8:].mean()).sum())
    assert 1<=rank<31
    q=U[:,:rank]
    good=(((a@q).square().sum(1)+(b@q).square().sum(1))*.5>.88)
    assert good.sum()>max(150,4*rank)
    def axes(m):
        e,P=scatter(m)
        return P[:,e>max(.000001,.0002*float(e[0]))].T.contiguous().float()
    z=b[good]
    return (axes(a[good]),axes(z-z.mean(1,keepdim=True))),int(mask.sum())

class Pooled(Orbit):
    def __init__(self,src,aug,n=160):
        u,m=estimate(src,aug)
        self.n=n
        self.groups=[u,subspace('free',src.device)]
        self.df=[0]+[len(a)+len(b) for a,b in self.groups]
        assert self.df[-1]==63 and self.df[1]<63
        k=len(src)-4000
        self.warm=[Precision(src[:k],f,2.e-7)for f in (12,22,38,56)]
        self.test=Precision(src[k:],64,1.e-5)
        self.high=precise(src,n,2.e-8)
        print('pooled',m,describe([u]),flush=True)

if __name__=='__main__':
    assert sys.argv[3]in ('development','blind')
    execute(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='blind',('orbit',),True)
