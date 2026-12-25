"""Index the NekRS extension without decoding its answer files."""
import json
from pathlib import Path
import numpy as np
from . import guard as G,nek

N=160
TOTAL=N+G.TOTAL
PANELS=G.PANELS+("Nek",)
COUNTS=G.N+(N,)


def items(d35,observations=False):
    folder=d35/"nek"/"nek"
    for c in nek.CASES:
        k='Nek'+str(c)
        doc=json.loads((folder/'index'/(k+'.json')).read_bytes())
        assert doc["n"]==32 and doc["key"]==k
        assert len(set(doc["ids"]))==32 and all(s.startswith(k+'_')for s in doc["ids"])
        assert doc['facts']['Ra']==10**(5+c)
        t=nek.START[c]+nek.STEP[c]*np.arange(7)
        assert np.array_equal(np.asarray(doc["times"]),np.tile(t,(32,1)))
        for i,r in enumerate(doc['facts']['records']):
            url,pin=nek.remote(d35/'nek',c,i)
            assert r['source']==url and r['meta']==pin
            b=r['extents']
            assert len(b)==65
            assert sum(int(m[1])for m in b)==(nek.N+63*64)*nek.Z*4
            assert all(0<=int(o)<int(o)+int(n)<=nek.SIZE and len(h)==64 for o,n,h in b)
        for tag in ('observed','sealed'):
            assert G.tag(folder/tag/(k+'.npz'))==doc[tag]
        if observations:
            with np.load(folder/'observed'/(k+'.npz'))as z:
                yield doc["ids"],[k]*32,z["data"]
        else:yield doc["ids"],[k]*32,doc


def inventory(d35):
    a={}
    for ids,groups,m in items(d35):
        a[m["key"]]=dict(cases=len(ids),rayleigh=m["facts"]["Ra"],time=m["times"][0],
                         sha=G.H.digest(m),ids=G.H.digest(ids),input=m["observed"],
                         target=m["sealed"],run=groups[0])
    return dict(cases=N,meta=a,addresses=G.H.digest(G.D.GRID.tolist()))


def labels(d35,d32,d33):
    primary=G.labels(d32,d33)
    cases=np.asarray([("Nek",i,g)for ids,groups,m in items(d35)for i,g in zip(ids,groups)])
    out=np.concatenate([primary,cases])
    assert len(set(out[:,1]))==TOTAL and len(set(out[:,2]))==673
    return out


def order():
    return np.random.default_rng(3528011).permutation(TOTAL)


def check(d35,d32,d33):
    pins=G.check(d32,d33)
    path=Path(__file__).resolve().parent/"nek160.json"
    assert inventory(d35)==json.loads(path.read_bytes())
    pins[path.name]=G.tag(path)
    return pins


def release(d35,d32,d33,dest):
    pins=check(d35,d32,d33)
    rows=labels(d35,d32,d33)
    addr=G.addresses()
    obs=[]
    index=[]
    for k in PANELS:
        groups=items(d35,True)if k=="Nek"else G.index(d32,d33,k,True)
        for ids,g,x in groups:
            assert x.shape==(len(g),333) and np.isfinite(x).all()
            obs.append(x[:,G.D.FIXED].copy())
            index.extend((k,a,b)for a,b in zip(ids,g))
    assert np.array_equal(index,rows)
    x=np.ascontiguousarray(np.concatenate(obs)[order()])
    assert x.shape==(TOTAL,75) and np.isfinite(x).all()and x.dtype==np.float32
    G.save(dest/"readings.npy",x)
    return dict(inventories=pins,order=G.H.digest(rows.tolist()),locations=G.H.digest(addr.tolist()),
                file=G.tag(dest/"readings.npy"),array=G.digest(x),shape=list(x.shape),mode=G.MODE)
