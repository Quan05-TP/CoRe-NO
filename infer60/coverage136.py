"""Independent integer verification of exterior difference coverage."""
from pathlib import Path
from collections import Counter
import numpy as np,sys
from . import rank125 as m
from .registry import ar,table
from .report69 import archive

def count(g,points):
    target=np.array(m.l.CORE)
    assert points.shape==(33,2)and len(set(map(tuple,points)))==33
    fixed=m.shell.sensor(g,0)[0]
    np.testing.assert_array_equal(fixed[:9],points[:9])
    radius=np.abs(points+.5).max(1)
    assert radius.min()>=g+1.5 and radius.max()<64.
    L=lambda x:m.ident(x,"scalar")
    avail=Counter(L(x-y)for i,x in enumerate(points)for y in points[:i])
    needed=[L(x-y)for x in target for y in points]
    counts=np.array([avail[k]for k in needed])
    missed=sorted(set(needed)-set(avail))
    H=m.difference(len(points))
    P=np.eye(len(target))-1./len(target)
    if missed:
        B=np.asarray([[u==k for u in needed]for k in missed],float).reshape(-1,16,33)
        rank=np.linalg.matrix_rank((P@B@H.T).reshape(len(B),-1),tol=1.e-9)
    else:rank=0
    # No symmetry for a space-time cross covariance. Both endpoints
    # can trade places because all sites have two signed readings.
    signed={tuple(x-y)for x in points for y in points}
    cov=sum(tuple(x-y)in signed for x in target for y in points)
    assert cov==int(np.sum(counts>0))
    return dict(covered=cov,missed=len(missed),rank=int(rank),unique=len(set(needed)),
         once=int((counts==1).sum()),atleast_two=int((counts>1).sum()),
         min_radius=radius.min(),max_radius=radius.max(),norm=np.linalg.norm(points+.5,axis=1).mean())


def best(home):
    bank={}
    rows=[]
    chosen=[]
    for g in (14,4):
        orig=m.shell.sensor(g,0)[0]
        rows.append(dict(gap=g,limit=18,seed=0,**count(g,orig)))
        folder=home/"place136a"
        files=sorted(folder.glob(f"scan{g}_*.log"))
        assert len(files)==(12 if g==14 else 2)
        for f in files:
            _,bound,seed=f.stem.split("_")
            x=np.loadtxt(f,dtype=int)
            marker=x[-1]
            assert tuple(marker[:2])==(4000000,21)
            v=marker[4:].reshape(33,2)
            stats=count(g,v)
            assert stats["max_radius"]<int(bound)
            assert 528-stats["covered"]==int(marker[2])
            assert 528-stats["atleast_two"]==int(marker[3])
            row=dict(gap=g,limit=int(bound),seed=int(seed),**stats)
            rows.append(row)
            key=(stats["rank"] if "rank" in stats else 0,-stats["atleast_two"],stats["max_radius"],int(seed))
            if g not in bank or key<bank[g][0]:bank[g]=(key,v,row)
        _,sol,rec=bank[g]
        assert rec["covered"]==528
        print("layout",rec,flush=True)
        for a,(x,y)in enumerate(sol):chosen.append(dict(gap=g,site=a,x=x,y=y,pilot=int(a<9)))
    return rows,chosen


def layout(home,g):
    book=ar.get(home/"check136a"/"manifest.json")
    f=home/"check136a"/"solution.csv"
    assert book["sha256"][f.name]==ar.stamp(f)
    x=np.loadtxt(f,delimiter=",",skiprows=1,dtype=int)
    pts=x[x[:,0]==g,2:4]
    assert count(g,pts)["rank"]==0
    p=m.l.array(g)[0]
    v=np.r_[p[:27],np.asarray([(*u,t)for t in (-1,0)for u in pts[9:]])]
    assert v.shape==(75,3)and len(set(map(tuple,v)))==75
    np.testing.assert_array_equal(v[:27],p[:27])
    return v


def run(root,home):
    rows,chosen=best(home)
    table(root/"search.csv",rows)
    table(root/"solution.csv",chosen)
    archive(home,root,["search.csv","solution.csv"],"pack136_")
    for g in (14,4):layout(home,g)


if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
