"""Population experiment on registered integer sensor addresses only.

Stationary Gaussian levels on a torus, covariance identically zero past L.
A separate time series ends more than L ticks before the earliest pilot.
No sample, label, learned weight or fit is read by this file.
"""
import sys
from pathlib import Path
import numpy as np
from .grid68 import source_book,TARGET,layout,GAPS
from reach53.aperture import NAMES
from .registry import ar,table
from .report69 import archive

FOLDER="ident72a"
N=16
CENTER=N*np.eye(N,dtype=np.int64)-np.ones((N,N),np.int64)
RADIUS=.45


def rank(z):
    """Exact rank of the small integer Gram matrix by fraction-free elimination."""
    a=[[int(x)for x in r]for r in z]
    i=0
    prev=1
    for j in range(z.shape[1]):
        pivot=next((k for k in range(i,len(a))if a[k][j]),None)
        if pivot is None:continue
        a[i],a[pivot]=a[pivot],a[i]
        d=a[i][j]
        for k in range(i+1,len(a)):
            for c in range(j+1,len(a[k])):
                v=a[k][c]*d-a[i][c]*a[k][j]
                assert v%prev==0
                a[k][c]=v//prev
            a[k][j]=0
        i+=1
        prev=d
        if i==len(a):break
    return i


def key(x,y,n,dt):
    u=(x[...,None,0]-y[...,0])%n
    v=(x[...,None,1]-y[...,1])%n
    a=u*n+v
    b=(-u%n)*n+(-v%n)
    return np.where(dt<0,b,np.where(dt>0,a,np.minimum(a,b)))+n*n*np.abs(dt)


def coverage(sensor,n,limit):
    out=np.zeros(n*n*(limit+1),bool)
    if not len(sensor):return out
    frames={k:v[:,:2]for k in np.unique(sensor[:,2])
            for v in [sensor[sensor[:,2]==k]]}
    for k,now in frames.items():
        for j in range(limit+1):
            if k-j in frames:
                out[key(now,frames[k-j],n,j)]=True
    return out


def align(stations,n):
    dt=TARGET[:,None,2]-stations[:,2]
    k=key(TARGET,stations,n,dt)
    assert k.shape==(2*N,len(stations))
    return k


def evaluate(k,known,n,limit):
    free=(k<(limit+1)*n*n)&~known[np.minimum(k,len(known)-1)]
    gram=np.zeros((N,N),np.int64)
    ws=None
    count=0
    full=int(free.sum())
    for block in np.unique(k[free]):
        v=(k==block).astype(np.int64)
        z=CENTER@(v[N:]-v[:N])
        if not z.any():continue
        count+=1
        gram+=z@z.T
        # unit-variance white levels in both indistinguishable experiments
        bound=RADIUS**2*float((z*z).sum())/N**3
        if ws is None or ws[0]<bound:
            ws=(bound,int(block))
    value,best=ws or (0.,-1)
    if best>=0:
        assert best and not known[best]
        dt,r=divmod(best,n*n)
        dx,dy=divmod(r,n)
        sx,sy=(dx+n//2)%n-n//2,(dy+n//2)%n-n//2
        assert dt or (2*dx%n or 2*dy%n)
    else:sx=sy=dt=0
    r=rank(gram)
    assert r==np.linalg.matrix_rank(gram)and r<N
    return dict(unmatched=full,total=int((k<(limit+1)*n*n).sum()),directions=count,
                identifiable=N-1-r,ambiguous=r,witness_x=sx,witness_y=sy,witness_lag=dt,
                lower_bound_excess_mse=value)


def panel(g,n,limit):
    hist=source_book("Cavity",g)[0]
    coords=set(map(tuple,hist))
    common={(x,y)for x,y,t in coords if t==4 and (x,y,2)in coords and (x,y,3)in coords}
    aperture=np.array([(x,y,t)for x,y,t in hist if (x,y)in common and t%5>=2])
    assert len(aperture)==len(common)*12
    assert hist[:,2].max()+limit<28-4
    subsets={"none":hist[:0],"uniform":aperture,"all":hist}
    m={tag:coverage(u,n,limit)for tag,u in subsets.items()}
    assert not (m["uniform"]&~m["all"]).any()
    layouts=[("Pilot",layout("Cavity",g)[0,:27])]+list(zip(NAMES,layout("Cavity",g)))
    for name,stations in layouts:
        raw=coverage(stations,n,limit)
        k=align(stations,n)
        last=0
        for tag,visible in m.items():
            result=evaluate(k,visible|raw,n,limit)
            assert result["identifiable"]>=last
            last=result["identifiable"]
            yield dict(gap=g,side=n,limit=limit,layout=name,history=tag,past=len(subsets[tag]),
                      now=len(stations),visible=int((visible|raw).sum()),**result)


def main(home):
    rows=[row for g in GAPS for n in (128,160,256) for h in (0,1,4)
          for row in panel(g,n,h)]
    assert len(rows)==378
    dest=home/FOLDER
    table(dest/"ambiguity.csv",rows)
    for r in rows:
        if r["side"]==160 and r["limit"]==4:
            print(r["gap"],r["layout"],r["history"],r["identifiable"],r["unmatched"],
                  round(r["lower_bound_excess_mse"],6),flush=True)
    archive(home,dest,["ambiguity.csv"],"ident72_")


if __name__=="__main__":
    main(Path(sys.argv[1]))
