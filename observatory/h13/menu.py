"""One immutable sampling contract. Index order is time, channel, row, column."""
import numpy as np

PILOT=np.array([(0,0),(0,11),(0,19),(4,4),(9,15),(11,0),(13,19),(16,9),(19,0),(19,19)])
EXTRA=np.array([
    [(0,6),(3,15),(6,19),(15,4),(15,14)],
    [(2,1),(3,19),(16,19),(19,3),(19,16)],
    [(8,4),(8,15),(10,4),(11,4),(11,15)],
    [(4,8),(4,9),(4,11),(15,8),(15,10)],
    [(15,9),(9,16),(4,8),(15,12),(9,4)],
    [(4,12),(7,4),(7,15),(12,15),(15,7)]])
NAMES=("Farthest","Balanced","Column0","Column1","Base","Packet")
SPANS=((4,5,6,7,8),(0,2,4,6,8))
FIELDS=("scalar","row","column","paired")
ACTIONS=tuple((k,i,j) for k in range(len(EXTRA)) for i in range(2) for j in range(4))
CENTER=np.indices((4,4)).reshape(2,-1).T+8
POLICIES=("Active","Physics","Fixed","Random","Short","Scalar","Farthest","NoSpace")
def block(coords,times,channel):
    rows=[]
    for t in times:
        for j,(a,b) in enumerate(coords):
            # At two of the five sites read the more tangential component.
            radial=int(abs(b-9.5)>abs(a-9.5))
            c=channel if channel!=3 else 1+(radial ^ (j%2))
            rows.append((t,c,a,b))
    return np.array(rows,dtype=np.int64)

FIRST=block(PILOT,SPANS[0],0)
OPTIONS=np.stack([block(EXTRA[k],SPANS[i],j) for k,i,j in ACTIONS])
PLANS=np.stack([np.vstack([FIRST,x]) for x in OPTIONS])


def select(x,coords):
    u=np.asarray(x)
    if u.ndim!=5 or u.shape[1:]!=(9,3,20,20):
        raise ValueError("expected [n,9,3,20,20] data")
    n=len(u)
    c=np.broadcast_to(coords,(n,*coords.shape[-2:]))
    if c.dtype.kind not in 'iu' or np.any(c<0) or np.any(c>=[9,3,20,20]):
        raise ValueError("bad sample indices")
    if ((c[:,:,2:]>=5)&(c[:,:,2:]<15)).all(-1).any():
        raise ValueError("interior sample")
    z=u[(np.arange(n)[:,None],)+tuple(c.transpose(2,0,1))]
    if not np.isfinite(z).all():
        raise ValueError("missing measurement")
    return z.astype(float)


def acquire(x,decide):
    p=select(x,FIRST)
    k=np.asarray(decide(p.copy()))
    if k.shape!=(len(p),) or k.dtype.kind not in 'iu' or k.min()<0 or k.max()>=len(PLANS):
        raise ValueError("wrong decisions")
    return np.column_stack([p,select(x,OPTIONS[k])]),k


def normalize(z,ids):
    """Offload physical units only using observed values, separately per field."""
    z=np.asarray(z,dtype=float)
    channels=PLANS[ids,:,1]
    if z.shape!=channels.shape or not np.isfinite(z).all():
        raise ValueError("observations")
    out=np.zeros_like(z)
    for j in range(3):
        mask=channels==j
        n=mask.sum(1,keepdims=True).clip(1)
        centered=(z-(mask*z).sum(1,keepdims=True)/n)*mask
        std=np.sqrt((centered**2).sum(1,keepdims=True)/n)
        std=std.clip(1.e-8)
        if j==0:
            scale=std
        out+=centered/std
    return out,scale


def movement(y):
    v=y.astype(float).reshape(len(y),2,10,10)
    return (v[:,1,3:7,3:7]-v[:,0,3:7,3:7]).reshape(-1,16)
