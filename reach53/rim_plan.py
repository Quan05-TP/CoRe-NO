"""Immutable placement catalogue for the angular-coverage diagnostic.

All coordinates refer to the same four-by-four target. Keep the old
Chebyshev exclusion zone even on the diagonals. No interior sensors.
"""
from functools import lru_cache
import numpy as np
from .geometry import CORE, GAPS, PRIMARY, rot
from .frames import frames, transform

LAYOUTS=("Tight","Wide","Even","Angular","Pairs","Ends","InnerOuter","Radial")
K=len(LAYOUTS)
STRIDES=(1,2)


def rings(g):
    """Six stations per sector and a 25th singleton.

    For tight and wide recover the original 25 sites exactly. For all
    six-point layouts build two perpendicular opposing pairs of sectors
    by exact quarter turns. Keep the asymmetric landmark from Tight.
    """
    assert g in GAPS
    near=-2-g
    last=PRIMARY[4*GAPS.index(g)].sites()[24]
    def symmetric(offsets,r=near):
        return [(r,q)for q in [-1-i for i in offsets[::-1]]+list(offsets)]
    # Midpoints of 6 equal angles on a side of the square, rounded to
    # the nearest mesh point. Explicit lower spacing for the smallest gap.
    r=-near-.5
    e=[max(0,min(-near-2,int(r*v)))for v in (1/6,3/6,5/6)]
    a=[max(0,min(-near-2,int(r*np.tan(np.pi*v/24))))for v in (1,3,5)]
    def ordered(x):
        z=sorted(x)
        for i in range(1,len(z)):z[i]=max(z[i],z[i-1]+1)
        assert len(set(z))==len(z) and z[-1]<-near-1
        return z
    e,a=map(ordered,(e,a))
    rim=-near-2
    if a==e:a=[0,1,rim-1]
    zones=[
        symmetric([0,1])+symmetric([0],-18),
        symmetric([1,3])+symmetric([1],-18),
        symmetric(e),symmetric(a),
        symmetric([0,e[-1]-1,e[-1]]),
        symmetric([0,1,rim]),symmetric([0,rim])+symmetric([0],-18),
        symmetric([0])+symmetric([max(1,int(.6*r))])+symmetric([min(13,rim+2)],-18)
    ]
    entries=[]
    for name,sector in zip(LAYOUTS,zones):
        key=PRIMARY[4*GAPS.index(g)+2].sites()[24] if name=='Wide' else last
        pts=tuple(rot(p,t)for t in range(4)for p in sector)+(key,)
        assert len(set(pts))==25,(g,name,pts)
        assert all(g+1.5<=max(abs(i+.5),abs(j+.5))<=17.5 for i,j in pts)
        assert not set(pts).intersection(CORE)
        assert np.all(np.asarray(pts[:12])+np.asarray(pts[12:24])==-1)
        if name in LAYOUTS[:2]:
            l=PRIMARY[4*GAPS.index(g)+2*LAYOUTS.index(name)]
            assert pts==tuple(map(tuple,l.xy()))
        entries.append(pts)
    return entries


@lru_cache(maxsize=1)
def axes():
    pts=np.asarray([rings(g) for g in GAPS])
    n=pts.shape[0]*K
    xy=pts.reshape(n,25,2)+.5
    p=np.stack([transform(v[:24])for v in pts.reshape(n,25,2)])
    perm=np.concatenate((p,np.full((n,8,1),24,dtype=int)),axis=2)
    coords=xy[np.arange(n)[:,None,None],perm]@frames().transpose(0,2,1)[None]
    assert np.all(coords[:,:,:24]==xy[:,None,:24])
    return dict(xy=xy,perm=perm,coords=coords,back=np.argsort(transform(CORE),axis=-1))


def sites():
    return sorted({p for g in GAPS for u in rings(g)for p in u})


def slots():
    s=sites()
    return np.array([[[s.index(p)for p in v]for v in rings(g)]for g in GAPS])


def frames_at(s):
    assert s in STRIDES
    return np.array([-2*s,-s,0])+4
