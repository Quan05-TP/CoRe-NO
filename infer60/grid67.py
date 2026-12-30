"""Pure address book for the isolated-hole transfer experiment."""
from functools import lru_cache
import numpy as np
from reach53.aperture import CORE, design, NAMES

PANELS=("Sphere","Channel","Wake","Accretion","Source")
MAIN=PANELS[:2]
HISTORY=PANELS[:4]
CLOCKS=("time","fixed")
GAPS=(14,4)
CAL=tuple(range(4,40,5))
SHIFTS=(-40,-38,-36,-34,34,36,38,40)
PROXIES=len(CAL)*len(SHIFTS)
SIZE=dict(Sphere=(225,128,256),Channel=(101,128,32),Wake=(80,240,100),
          Accretion=(401,192,96),Source=(61,37,25))
RUNS=dict(zip(PANELS,(76,26,3,2,24)))
GRID=dict(Sphere=((40,64,88),(72,128,184),tuple(range(80,225,16))),
          Channel=((58,64,70),(16,),tuple(range(56,101,4))),
          Wake=((130,150,170),(36,50,64),tuple(range(48,80))),
          Accretion=((68,96,124),(32,48,64),tuple(range(80,401,8))),
          Source=((18,),(12,),tuple(range(31,61))))
TARGET=np.array([(a,b,t)for t in (-1,0) for a,b in CORE],dtype=np.int64)
VAULT="eea2dec7988488ba12759f5944746d85f6fd159ab8434db62afbd54778c5630e"


def gaps(panel):
    assert panel in PANELS
    return (8,4) if panel=="Source" else GAPS


def centers(p):
    return tuple((i,j)for i in GRID[p][0]for j in GRID[p][1])


def tally(p):
    return RUNS[p]*len(centers(p))*len(GRID[p][2])


def key(p,g):
    assert g in gaps(p)
    return p+"_"+str(g)


@lru_cache(None)
def layout(p,g):
    assert g in gaps(p)
    x=design(g).copy()
    if p in ("Source","Channel"):
        w=SIZE[p][2]//2
        x[...,1]=x[...,1].clip(-w,w-1)
    assert x.shape==(6,75,3) and (x[:,:27]==x[:1,:27]).all()
    assert np.max(np.abs(x[...,:2]+.5),axis=-1).min()>=g+1.5
    assert len(set.intersection(*[set(map(tuple,z))for z in x]))==27
    assert all(len(set(map(tuple,z)))==75 for z in x)
    for z in x:
        times={}
        for i,j,t in z:times.setdefault((i,j),set()).add(t)
        assert all({-1,0}<=v for v in times.values())
    assert x[...,2].min()==-4 and x[...,2].max()==0
    x.flags.writeable=False
    return x


def check_addr(p,x):
    t,m,n=SIZE[p]
    assert x.shape[-1]==3 and x.dtype.kind=="i"
    assert np.all(x>=0) and np.all(x<np.array((m,n,t)))


def queries(p,g,center):
    z=layout(p,g)
    base=np.array([(*center,t)for t in GRID[p][2]])
    x=z[None]+base[:,None,None]
    y=TARGET[None]+base[:,None]
    check_addr(p,x)
    check_addr(p,y)
    assert not set(map(tuple,x.reshape(-1,3))).intersection(map(tuple,y.reshape(-1,3)))
    return x,y


@lru_cache(None)
def source_book(p,g):
    """Return the actual distinct scalar addresses as offsets and their inverse map."""
    assert p in HISTORY
    z=layout(p,g)
    offsets=np.array([(0,r,t)if p=="Sphere"else(r,0,t) for t in CAL for r in SHIFTS])
    a=np.concatenate((z.reshape(-1,3),TARGET))
    all_addr=a[None]+offsets[:,None]
    coords=all_addr.reshape(-1,3)
    # Both proxy measurements and proxy responses must be exterior to the
    # *same* fixed missing square, even at its corners or at past times.
    assert np.max(np.abs(coords[:,:2]+.5),axis=1).min()>=g+1.5
    assert coords[:,2].max()<min(GRID[p][2])-4 and coords[:,2].min()==0
    union,inverse=np.unique(coords,axis=0,return_inverse=True)
    ix=inverse.reshape(all_addr.shape[:2])
    assert np.array_equal(union[ix],all_addr)
    x=ix[:,:450].reshape(PROXIES,6,75)
    y=ix[:,450:].reshape(PROXIES,2,16)
    assert np.all(x[:,:,:27]==x[:,:1,:27])
    assert all(set(a.flat).isdisjoint(b.flat)for a,b in zip(x,y))
    for i,j in centers(p):check_addr(p,union+np.array((i,j,0)))
    assert len(union)<all_addr.shape[0]*all_addr.shape[1]
    for v in (union,x,y):v.flags.writeable=False
    return union,x,y


def prices(p,g):
    card=len(set(map(tuple,layout(p,g).reshape(-1,3))))
    return dict(packet=75,union_at_one_site=card,
                unique_history=len(source_book(p,g)[0])if p in HISTORY else 0,
                paid_history_without_sharing=(card+32)*PROXIES if p in HISTORY else 0,
                all_array_entries=(6*75+32)*PROXIES if p in HISTORY else 0)


def plans():
    return [(p,g)for p in PANELS for g in gaps(p)]


if __name__=="__main__":
    for p,g in plans():
        for c in centers(p):queries(p,g,c)
        print(p,g,tally(p),prices(p,g))
