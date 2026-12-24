"""Verify temporal chains of the public 3D convection file before sampling."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import numpy as np
import h5py
from horizon27.waves import Reader, run
from observatory.h15.ranges import request, sha, put, write
from .sampling import uniform, saved, deposit

REV = "2538b3f2ef09303295e62237d5c1c4a78c0772f4"
URL = ("https://huggingface.co/datasets/chelseajohn/FNOBenchmark/resolve/"+REV+
       "/RBC3D_64x64x32_Ra1e5_dt0_5_solution.h5")
OID = "cc6c511abb56c22b4e9042af068f94fc8dfb051bd69c8dae15a7238947047b2f"
TOTAL = 12588168512
STATES = 2401
TEMP = 3
LENGTH = 524288
OFFS = (13632,6294091072)


def offset(i,v=0):
    assert 0<=i<STATES and v in (0,1)
    return OFFS[v]+(i*5+TEMP)*LENGTH


def header(root):
    r=Reader(root/"rbc3dmeta")
    r.url,r.size=URL,TOTAL
    with h5py.File(r,"r") as f:
        meta=f["infos"]
        assert meta["nSimu"][()]==6 and meta["nSamplesTotal"][()]==STATES
        assert meta["outType"][()]==b"solution"
        for k in ("dtInput","dtSample","dtData"):
            assert abs(float(meta[k][()])-.5)<1.e-12
        for j,k in enumerate(("inputs","outputs")):
            u=f[k]
            assert u.dtype.str=="<f4" and u.chunks is None and u.shape==(STATES,5,64,64,32)
            assert u.id.get_offset()==OFFS[j]
        z=meta["zGrid"][()]
    assert np.allclose(z,.5+.5*np.cos(np.pi*(.5+np.arange(32))/32))
    q=np.eye(20)[(z*20).astype(int)].T
    assert np.all(q.sum(1)>0)
    return q/q.sum(1,keepdims=True)


def corner(root,i,v):
    f=root/"corners"/f"{i}_{TEMP}_{v}.bin"
    if not f.exists():
        put(f,request(URL,offset(i,v),1024,TOTAL,tries=5)[0])
    b=f.read_bytes()
    assert len(b)==1024
    return sha(b)


def chains(root,workers=5):
    # x=0, y=0:8 across the vertical coordinate, at most 1/512 of volume.
    # No central region at any scored time is examined here.
    def task(i):
        return corner(root,i,0),corner(root,i,1)
    with ThreadPoolExecutor(workers) as pool:
        pairs=list(pool.map(task,range(STATES)))
    seq=[h for h,_ in pairs]
    future=[h for _,h in pairs]
    assert len(set(seq))==len(set(future))==STATES
    cut=[0]+[i for i in range(1,STATES) if seq[i]!=future[i-1]]+[STATES]
    assert set(seq)&set(future)==set(seq)-{seq[i]for i in cut[:-1]}
    print("trajectory boundaries",cut,flush=True)
    assert len(cut)==7 and min(np.diff(cut))>=112
    write(root/"chains.json",dict(boundaries=cut,pairs=pairs,source=URL))
    return cut


def indices(cut):
    for j,(a,b) in enumerate(zip(cut,cut[1:])):
        for k,i in enumerate(np.rint(np.linspace(a,b-7,16)).astype(int)):
            assert a<=i and i+6<b
            yield j,k,int(i)


def volume(work):
    root,j,k,i,q=work
    key=f"Roll{j}{k:02}"
    rec=root/"records"
    if saved(rec,key):
        return key
    raw=[request(URL,offset(t),LENGTH,TOTAL,tries=5)[0] for t in range(i,i+7)]
    assert all(sha(b[:1024])==corner(root,i+s,0)for s,b in enumerate(raw))
    a=np.frombuffer(b"".join(raw),"<f4").reshape(7,64,64,32)
    h=uniform(64)
    # Two horizontal slabs straddling the middle of the fluid, two
    # vertical planes. These are correlated views of the same flow.
    planes=[h@a[...,l:l+2].mean(-1)@h.T for l in (12,18)]
    planes.extend(h@a[:,:,y,:]@q.T for y in (16,48))
    deposit(rec,key,planes,[key+p for p in ("H0","H1","V0","V1")],
            np.tile(.5*np.arange(i,i+7),(4,1)),url=URL,oid=OID,index=i,run=j,
            raw=[sha(b)for b in raw],channel=TEMP)
    return key


if __name__=="__main__":
    root=Path(sys.argv[1])
    workers=int(sys.argv[2])
    mat=header(root)
    runs=chains(root,workers)
    run(((root,j,k,i,mat) for j,k,i in indices(runs)),volume,workers)
