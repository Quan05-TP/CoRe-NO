"""Load only the already released H29 panel and independent simulations."""
import json
import numpy as np
from inverse29 import custody as C, sampling
from continuum25 import intake as I

GRID=sampling.SITES
FIXED=np.searchsorted(sampling.INDICES,I.arrays()[C.A.MODE])
START=FIXED[:16]
assert np.array_equal(GRID[FIXED],I.sites()[I.arrays()[C.A.MODE]])
assert np.all(GRID[START[:8],2]==0)
assert np.array_equal(GRID[START[:8]],GRID[START[8:]]+[0,0,1])


def history(old,cache):
    vals=[]
    i,j,t=GRID.T
    for name in C.A.PANELS[:2]:
        base=old/"sealed"/name
        for u in range(948,1236):
            f=base/"cache"/f"{u}.npz"
            record=json.loads((base/"proof"/f"{u}.json").read_bytes())
            assert C.H.checksum(f)==record["input"]
            with np.load(f)as h:vals.append(h["x"][12+t,i,j][None])
    record=old/"records"
    for key,n in C.keys():
        assert sampling.saved(record,key)
        with np.load(record/"observed"/(key+".npz"))as h:vals.append(h["data"])
    x=np.concatenate(vals,0)
    assert x.shape==(2208,333)
    oldx,_=C.blocks(record,"observed")
    y=C.blocks(record,"sealed")[0][:,I.CORE]
    assert np.array_equal(x[:,FIXED],oldx)
    assert y.shape==(2208,16)
    np.savez(cache,x=x,y=y)
    return x,y


def unpack(v):
    assert v.shape[-1]==493
    return v[...,:333],v[...,333+I.CORE]


def source(root,name,split):
    assert split in ("Study","Cal","Check")
    with np.load(root/(name+split+".npz"))as d:
        v=d["values"]
        n=len(v)
        if name=="flow":
            assert v.ndim==5 and v.shape[3]==2
            for k,view in enumerate(["H","V"]):
                for i,gap in enumerate(d["gaps"]):
                    a=v[:,i,:,k].reshape(-1,493)
                    yield name+view+str(gap),unpack(a),np.repeat(np.arange(n),len(a)//n)
        else:
            a=v.reshape(-1,493)
            yield name,unpack(a),np.repeat(np.arange(n),len(a)//n)


def reports(old):
    x,y=old
    for name,sl in C.A.CUT.items():
        if name=="Roll":
            for k,view in enumerate(("H","V")):
                rows=np.arange(len(x))[sl].reshape(-1,4)[:,2*k:2*k+2].ravel()
                yield name+view,(x[rows],y[rows]),np.repeat(np.arange(6),32)
        else:
            a=np.arange(len(x))[sl]
            if name.startswith("Devito"):
                g=np.searchsorted(C.A.MODELS,(a-1104)//2,side="right")-1
            else:g=np.arange(len(a))
            yield name,(x[a],y[a]),g
