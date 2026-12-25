"""Temperature proxy for The Well and concentration for TurMix3D.

Use the native scalar, with RTI label corresponding to the provider's
normalized concentration under t0_fields/density. This code runs locally.
"""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py
from inverse29.sampling import deposit,saved,uniform
from observatory.h15.rbc import Index
from observatory.h15.ranges import put,request,sha
from inverse29.periodic import pull

RAD="https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D/resolve/2ee7756575ff6f90981d0308cbcb6a2ab5995bdc/"
RT="https://huggingface.co/datasets/pmukhop/rti-dataset-boussinesq/resolve/076f4327d853be604c83b17132e185aaf971ecbe/"
COOL=("0.03","0.06","0.10","0.18","0.32","0.56","1.00","1.78","3.16")
X=(16,48,80,112)
Q=uniform(128)


def times(step):
    return np.array([j+k*np.arange(-4,3)for j in (24,52,84)for k in (1,step)])


class Remote(Index):
    def __init__(self,folder,url):
        self.folder=folder
        self.url=url
        self.pos=self.calls=0
        self.size=None
        self.page(0)

    def block(self,offset,n):
        f=self.folder/"parts"/f"{offset}-{n}"
        if not f.exists():
            put(f,pull(self.url,offset,n,self.size))
        raw=f.read_bytes()
        assert len(raw)==n
        return raw


def metadata(obj,shape):
    assert (obj.shape==shape and obj.dtype.str=="<f4" and obj.chunks is None
        and obj.compression is None and not obj.shuffle and not obj.fletcher32)
    return obj.id.get_offset()


def thermal(root,part,c,workers):
    url=RAD+"data/"+part+"/turbulent_radiative_layer_tcool_"+c+".hdf5"
    key="Cooling"+part+c.replace(".","")
    if saved(root/"records",key):return
    f=Remote(root/"mix"/key,url)
    with h5py.File(f,"r")as h:
        assert h.attrs["n_trajectories"]==1 and abs(float(h.attrs["tcool"])-float(c))<1.e-4
        t=h["dimensions/time"][()].astype(float)
        assert t.shape==(101,) and np.diff(t).min()>0.
        addr={k:metadata(h["t0_fields/"+k],(1,101,128,384))for k in ("density","pressure")}
    # The time series are contiguous in uncompressed native HDF5 order.
    n=128*384*4*101
    parts=[(name,j,min(1<<22,n-j))for name in addr for j in range(0,n,1<<22)]
    def job(k):
        name,j,count=k
        return f.block(addr[name]+j,count)
    blocks={}
    with ThreadPoolExecutor(workers)as pool:
        for k,data in zip(parts,pool.map(job,parts)):blocks[k]=data
    refs=[[addr[k]+j,nbytes,sha(blocks[k,j,nbytes])] for k,j,nbytes in parts]
    a={k:np.frombuffer(b"".join(data for (a,j,n),data in blocks.items()if a==k),
        "<f4").reshape(101,128,384) for k in addr}
    assert (a["density"]>0.).all() and (a["pressure"]>0.).all()
    tmp=a["pressure"]/a["density"]
    date=times(4)
    y=Q@tmp[date,: ,128:256]@Q.T
    ids=[f"Cooling-{part}-{c}-{v[4]}-{v[1]-v[0]}"for v in date]
    deposit(root/"records",key,y,ids,t[date],url=url,split=part,cooling=c,
        raw=refs,first=sha(tmp[0].tobytes()),second=sha(tmp[1].tobytes()),indices=date.tolist())
    print("stored",key,len(ids),flush=True)


def concentration(root,part,workers):
    url=RT+"data/"+part+"/normSetV2-256_256norm.h5"
    key="Mix"+part
    if saved(root/"records",key):return
    f=Remote(root/"mix"/key,url)
    num=3 if part=="train"else 1
    with h5py.File(f,"r")as h:
        t=h["dimensions/time"][()].astype(float)
        assert t.shape==(101,) and np.diff(t).min()>0.
        addr=metadata(h["t0_fields/density"],(num,101,128,128,128))
        for ax in "xyz":
            grid=h["dimensions/"+ax][()]
            assert grid.shape==(128,) and (np.diff(grid)>0).all()
    dates=times(3)
    planes=sorted(set(dates.ravel().tolist())|{0})
    todo=[(j,k,x)for j in range(num)for k in planes for x in X]
    n=128*128*4
    def job(idx):
        j,k,x=idx
        offset=addr+((j*101+k)*128+x)*n
        raw=f.block(offset,n)
        return [int(offset),n,sha(raw)],np.frombuffer(raw,"<f4").reshape(128,128)
    trace=[]
    field={}
    with ThreadPoolExecutor(workers)as pool:
        for idx,(meta,array)in zip(todo,pool.map(job,todo)):
            trace.append(meta)
            field[idx]=array
    ids=[];rows=[];ticks=[];starts=[]
    for j in range(num):
        starts.append(sha(b"".join(field[j,0,x].tobytes()for x in X)))
        for x in X:
            for v in dates:
                a=np.stack([field[j,int(k),x]for k in v])
                rows.append(Q@a@Q.T)
                ticks.append(t[v])
                ids.append(f"Mix-{part}-{j}-{x}-{v[4]}-{v[1]-v[0]}")
    deposit(root/"records",key,rows,ids,np.array(ticks),url=url,split=part,
        raw=trace,first=starts,indices=dates.tolist(),planes=X)
    print("stored",key,len(ids),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    workers=int(sys.argv[2])
    if "mix" in sys.argv[3:]:
        for p in ("test","valid","train"):concentration(root,p,workers)
    if "cool" in sys.argv[3:]:
        for c in COOL:
            for p in ("test","valid"):thermal(root,p,c,workers)
