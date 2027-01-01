"""H299. Coordinate-only design and low order finite elements for the RIGNO grids."""
from pathlib import Path
import numpy as np,scipy.sparse as sp
from scipy.spatial import Delaunay
from . import fetch298 as p
from .registry import ar
NODES=dict(Disk=16431,Elbow=14047)
PANELS=tuple(NODES)


def coords(home,k):
    b=home/p.STAGE/(k+".geo")
    if b.exists():a=np.fromfile(b,dtype="<f4").reshape(-1,2)
    else:
        import h5py
        with h5py.File(home/p.STAGE/p.TASK[k][0],"r")as z:a=z["x"][0,0]
    assert a.shape==(NODES[k],2)and np.unique(a,axis=0).shape==a.shape
    return a.astype(float)


def spec(k):
    if k=="Disk":return np.array([.5,.5]),1.
    assert k=="Elbow"
    # Radius r at (r,r) solves r = sqrt(2)*(.5-r).
    r=1.-1./np.sqrt(2.)
    return np.array([r,r]),r


def select(xy,k):
    ctr,rad=spec(k)
    d=np.linalg.norm(xy-ctr,axis=1)
    order=np.lexsort((xy[:,1],xy[:,0],d))
    core=order[:16]
    avail=order[d[order]>=rad/2.]
    a=xy[avail]
    current=d[avail].copy()
    choices=[int(np.argmax(current))]
    current=np.full(len(avail),np.inf)
    for i in range(420):
        current=np.minimum(current,((a-a[choices[-1]])**2).sum(1))
        choices.append(int(np.argmax(current)))
    take=avail[choices]
    assert len(np.unique(np.r_[take,core]))==437 and d[core].max()<rad/2.
    return take[:388],take[388:],core


def mesh(xy,k):
    tri=Delaunay(xy).simplices
    if k=="Elbow":
        mean=xy[tri].mean(1)
        tri=tri[~(mean>.5).all(1)]
    x=xy[tri]
    dx=x[:,1:]-x[:,:1]
    area=np.abs(dx[:,0,0]*dx[:,1,1]-dx[:,0,1]*dx[:,1,0])*.5
    assert area.min()>1.e-12
    e=np.roll(x,1,axis=1)-np.roll(x,2,axis=1)
    stiff=(e@e.swapaxes(1,2))/(4.*area[:,None,None])
    mass=(1.+np.eye(3))*area[:,None,None]/12.
    n=len(xy)
    i=np.broadcast_to(tri[:,:,None],stiff.shape).flatten()
    j=np.broadcast_to(tri[:,None,:],stiff.shape).flatten()
    def csr(a):return sp.coo_matrix((a.flatten(),(i,j)),(n,n)).tocsr()
    S=csr(stiff)
    M=csr(mass)
    # Edge multiplicities detect the discrete boundary.
    count=csr(np.ones_like(stiff))
    left,right=(count==1.).nonzero()
    b=np.unique(left[left!=right])
    interior=np.setdiff1d(np.arange(n),b)
    assert abs(S@np.ones(n)).max()<1.e-7
    assert abs(area.sum()-(np.pi if k=="Disk"else .75))<.001
    assert (S-S.T).nnz==0 and (M-M.T).nnz==0
    return S,M,interior,b,tri


def audit(home,k):
    xy=coords(home,k)
    a,b,c=select(xy,k)
    S,M,interior,edge,tri=mesh(xy,k)
    ctr,r=spec(k)
    d=np.linalg.norm(xy-ctr,axis=1)
    context=np.r_[a,b]
    assert np.isin(c,interior).all()
    out=dict(panel=k,count=len(xy),elements=len(tri),boundary=len(edge),area=float(M.sum()),
             center=ctr.tolist(),radius=r,observed_min=float(d[context].min()),target_max=float(d[c].max()),
             boundary_history=int(np.isin(a,edge).sum()),boundary_late=int(np.isin(b,edge).sum()),
             design=ar.sha(np.r_[context,c].astype("<i8").tobytes()),
             xy=ar.sha(xy.astype("<f4").tobytes()))
    print(out,flush=True)
    return out


if __name__=="__main__":
    for k in PANELS:audit(Path("."),k)
