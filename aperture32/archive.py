"""Curator for H32. Do not put any reference array in a reader packet."""
import json,io
from pathlib import Path
import h5py
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from observatory.h15 import rbc
from observatory.h15.ranges import request,put,write,sha
from inverse29.sampling import deposit,saved,uniform


SMOKE="https://huggingface.co/datasets/pdearena/NavierStokes-2D/resolve/cd99556a883a20acb9102c1f4bfdfae66ae33495/"
FILES=(126488,142303,153464,234661,350240,403421,429973,433343)
STAR="https://huggingface.co/datasets/polymathic-ai/convective_envelope_rsg/resolve/6eae51fa43b0ae03bf98c64c4b8e1892278d0fab/data/test/"


class Index(rbc.Index):
    def __init__(self,root,url):
        self.folder=root/"metadata"/Path(url).stem
        self.url=url
        self.size=None
        self.pos=self.calls=0
        self.page(0)


def fixed(root,item):
    name=f"Smoke{item}"
    folder=root/"records"
    if saved(folder,name):return
    url=SMOKE+f"NavierStokes2D_test_{item}_0.50000.h5"
    tab=Index(root,url)
    with h5py.File(tab,"r")as f:
        v=f["test/u"]
        n,t,h,w=v.shape
        assert n==25 and t==14 and h==w==128
        assert v.chunks is None and v.dtype.str=="<f8"
        assert np.all(f["test/buo_y"][:]==.5)
        when=f["test/t"][:]
        assert np.all(np.diff(when,axis=1)>0.) and np.all(when==when[:1])
        offset=v.id.get_offset()
        assert offset is not None
    a=uniform(128)
    raw=[]
    selected=[]
    initial=[]
    for j in range(0,n,5):
        pos=offset+j*14*128*128*8
        buf=request(url,pos,5*14*128*128*8,tab.size)[0]
        raw.append(sha(buf))
        y=np.frombuffer(buf,"<f8").reshape(5,14,128,128)
        assert np.isfinite(y).all()
        initial.extend(sha(field.tobytes())for field in y[:,0])
        selected.append(a@y[:,5:12]@a.T)
    assert len(set(initial))==n
    deposit(folder,name,np.concatenate(selected),[name+"_"+str(j)for j in range(n)],
            when[:,5:12],source=url,first=initial,digests=raw)
    print(name,n,"complete",flush=True)


def smoke(root,old,workers=2):
    h18={json.loads(p.read_bytes())["initial"]for p in (old/"smoke"/"proof").glob("*.json")}
    assert len(h18)==152,len(h18)
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(lambda item:fixed(root,item),FILES))
    z=[]
    for i in FILES:
        q=json.loads((root/"records"/"index"/f"Smoke{i}.json").read_bytes())
        z.extend(q["facts"]["first"])
    assert len(set(z))==len(z)==200 and set(z).isdisjoint(h18)
    print("unique",len(z),len(h18),flush=True)


def stellar(root,num,workers=3):
    tab=Index(root,STAR+f"convective_envelope_rsg_trajectories_{num}.hdf5")
    folder=root/"records"
    with h5py.File(tab,"r")as f:
        v=f["t0_fields/density"]
        assert v.chunks is None and v.dtype.str=="<f4" and v.shape==(1,100,256,128,256)
        assert list(f["dimensions"].attrs["spatial_dims"])==["r","theta","phi"]
        fields=[f["dimensions/"+key][:]for key in ("r","theta","phi","time")]
        r,theta,phi,t=fields
        assert all(np.all(np.diff(a)>0.)for a in fields)
        np.testing.assert_allclose(r[[24,48,72]],[404.4446,541.3903,724.7064],atol=.12)
        assert abs(np.diff(t)-8.).max()<.04
        offset=v.id.get_offset()
        assert offset is not None
    def obtain(j):
        t0,z=j
        key=f"Star{num}_{t0}_{z}"
        if saved(folder,key):return
        block=128*256*4
        raw=[request(tab.url,offset+(frame*256+z)*block,block,tab.size)[0]
                    for frame in range(t0,t0+7)]
        d=np.frombuffer(b"".join(raw),"<f4").reshape(7,128,256)
        assert np.isfinite(d).all()
        a=uniform(64)
        fields=np.stack([a@d[:,32:96,u:u+64]@a.T for u in range(0,256,64)])
        deposit(folder,key,fields,[key+"_"+str(i)for i in range(4)],
                np.tile(t[t0:t0+7],(4,1)),radius=float(r[z]),source=tab.url,
                digests=[sha(b)for b in raw])
        print(key,"complete",flush=True)
    jobs=[(start,z)for start in (12,45,78)for z in (24,48,72)]
    with ThreadPoolExecutor(workers)as pool:list(pool.map(obtain,jobs))
