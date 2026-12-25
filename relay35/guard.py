"""Auditable exterior-only release and group checks.

The learning module has no need for these descriptors. They are kept in
the curator. Archive labels, times, units, alternate windows and other
sensor locations never appear in an input array.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from aperture32 import inventory as H,data as D
from reach33 import inventory as C
from relay34 import rooms_index as R


PANELS=H.PANELS+("CBL","Room","Mesh")
N=(308,308,200,108,288,288,768,5120,3072)
TOTAL=sum(N)
assert TOTAL==10460
MODE="Thermal1Now"


def tag(path):
    h=hashlib.sha256()
    with path.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()


def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v).data).hexdigest()


def check(d32,d33):
    r=Path(__file__).resolve().parents[1]
    a=r/"relay34"
    b=r/"reach33"
    cases={a/"full1500.json":H.inventory(d32),b/"cbl768.json":C.inventory(d33),
           a/"room5120.json":R.inventory(d33,"Room"),a/"mesh3072.json":R.inventory(d33,"Mesh")}
    for path,inv in cases.items():
        assert json.loads(path.read_bytes())==inv
        assert inv["addresses"]==H.digest(D.GRID.tolist())
    return {p.name:tag(p)for p in cases}


def addresses():
    coords=D.GRID[D.FIXED]
    assert coords.shape==(75,3)and np.unique(coords,axis=0).shape==(75,3)
    assert not np.any(np.all((coords[:,:2]>=5)&(coords[:,:2]<15),axis=1))
    assert coords[:,2].min()==-4 and coords[:,2].max()==0
    assert np.array_equal(coords,D.I.sites()[D.I.arrays()[MODE]])
    return coords


def index(d32,d33,panel,input_only=False):
    if panel in H.PANELS:
        if input_only:yield from H.inputs(d32,panel)
        else:
            for n,g,meta,initial,p in H.entries(d32,panel):yield n,g,meta
    else:
        mod,args=(C,(d33,))if panel=="CBL"else (R,(d33,panel))
        if input_only:yield from mod.inputs(*args)
        else:
            for n,g,meta,p in mod.entries(*args):yield n,g,meta


def labels(d32,d33):
    rows=[]
    for panel,count in zip(PANELS,N):
        group=[]
        for n,g,meta in index(d32,d33,panel):
            assert len(n)==len(g)
            group.extend((panel,u,v)for u,v in zip(n,g))
        assert len(group)==count
        rows.extend(group)
    assert len(set(t[1]for t in rows))==TOTAL and len(set(t[2]for t in rows))==668
    return np.array(rows)


def permutation():
    # The permutation is only used by the curator and the final scorer.
    return np.random.default_rng(3517049).permutation(TOTAL)


def save(path,data):
    if path.exists():
        assert np.array_equal(np.load(path,allow_pickle=False),data)
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb")as f:np.save(f,data,allow_pickle=False)


def release(d32,d33,dest):
    pins=check(d32,d33)
    rows=labels(d32,d33)
    addr=addresses()
    observed=[]
    metadata=[]
    for key in PANELS:
        for names,g,x in index(d32,d33,key,True):
            assert x.shape==(len(g),333) and np.isfinite(x).all()
            observed.append(x[:,D.FIXED].copy())
            metadata.extend((key,t,j)for t,j in zip(names,g))
    assert np.array_equal(metadata,rows)
    x=np.ascontiguousarray(np.concatenate(observed)[permutation()])
    assert x.dtype==np.float32 and x.shape==(TOTAL,75)and np.isfinite(x).all()
    save(dest/"readings.npy",x)
    return dict(inventories=pins,order=H.digest(rows.tolist()),
              locations=H.digest(addr.tolist()),file=tag(dest/"readings.npy"),
              array=digest(x),shape=list(x.shape),mode=MODE)


def units(x):
    # One common row-wise unit convention. Preserve signed shape and
    # unroll the multiplicative factor on increments only. No physical
    # zero is provided. A second arm will keep raw units unchanged.
    z=x.astype(np.float64)-x[:,:1].astype(np.float64)
    z-=z.mean(1,keepdims=True)
    rms=np.sqrt(np.mean(z*z,1,keepdims=True))
    a=np.where(rms>0.,rms/.085,1.)
    return (z/a).astype(np.float32),a


def test():
    addresses()
    x=np.random.default_rng(3504).normal(size=(14,75))
    x[0]=9.
    x[1]*=1.e-17
    y,u=units(x)
    assert np.isfinite(y).all() and np.isfinite(u).all()
    np.testing.assert_allclose(y*u,x-x.mean(1,keepdims=True),rtol=2.e-6,atol=1.e-29)
    np.testing.assert_allclose(units(x[2:]*.45+.22)[0],y[2:],atol=1.e-6)
    assert np.array_equal(permutation().argsort()[permutation()],np.arange(TOTAL))
