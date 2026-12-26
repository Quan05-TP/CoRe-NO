"""Curate previously frozen measured cases, without evaluating any model."""
from pathlib import Path
import h5py
import numpy as np
from . import acquire as A,solar as S,cases as C
from .geometry import CORE
from design43 import records as R

COORD=C.sites()+CORE
X,Y=np.asarray(COORD).T
FRAMES=np.arange(-4,1)
COUNTS={"Room":6144,"Plate":7776,"Solar":2250}


def audited(folder):
    seal=folder/"checks.json"
    meta=R.read(seal)
    for k,v in meta.get("files",meta).items():
        assert Path(k).name==k
        file=folder/k
        assert R.checksum(file)==(v if isinstance(v,str)else v["sha"])
    return meta,R.checksum(seal)


def extract(a,ends,gap):
    assert a.ndim==2 and a.shape[1]==len(COORD)
    j=ends[:,None]+gap*FRAMES
    assert j.min()>=0 and j.max()<len(a)
    return a[j]


def room(root,index):
    centers=np.arange(64)*64+320
    for i in range(1,5):
        folder=root/f"room{i}"
        m,index[folder.name]=audited(folder)
        assert m["md5"]==A.ROOM[i-1]
        with h5py.File(folder/"rir.h5","r")as f:
            assert float(np.asarray(f.attrs["fs"]).ravel()[0])==48000.
            np.testing.assert_array_equal(f.attrs["grid_dimensions"],[48,51,26])
            assert f["rir"].shape==(63648,4800)
            grid=f["grid"][:]
            for z in (2,8,14,21):
                for step in (1,2):
                    x=(47-19*step)//2+X*step
                    y=(50-19*step)//2+Y*step
                    ids=(z*51+y)*48+x
                    np.testing.assert_allclose(grid[:,ids],.02*np.stack([x,y,x*0+z]),atol=1.e-6)
                    j=np.argsort(ids)
                    sig=f["rir"][ids[j],:][j.argsort()].T.astype(float)
                    for gap in (2,6,12):
                        yield [0,i-1,step,gap],extract(sig,centers,gap)


def plate(root,index):
    ends=64+np.arange(48)*20
    for i,state in enumerate(A.PLATE):
        folder=root/state
        m,index[state]=audited(folder)
        assert m["tone"]==A.TONE
        with h5py.File(folder/"coordinates.h5","r")as f:grid=f["coordinates"][:]
        assert grid.shape==(2,483*483)
        with h5py.File(folder/"time.h5","r")as f:
            np.testing.assert_allclose(f["time"][:].reshape(-1),np.arange(1024)/1280000.,
                                       rtol=.00001,atol=1.e-12)
        sets=[]
        for x in (121,241,361):
            for y in (121,241,361):
                for step in (1,2,4):
                    u,v=x+step*(X-10),y+step*(Y-10)
                    ids=v*483+u
                    np.testing.assert_allclose(grid[:,ids],.009+.001*np.stack([u,v]),atol=1.e-6)
                    sets.append((step,ids))
        with h5py.File(folder/"data_z.h5","r")as f:
            a=f["data_z"]
            assert a.shape==(1024,483*483)
            # Bounded sequential reads, no dataset-wide centering.
            j,rev=np.unique(np.concatenate([v for k,v in sets]),return_inverse=True)
            buf=np.concatenate([a[t:t+16,:][:,j]for t in range(0,1024,16)])
            rev=rev.reshape(len(sets),-1)
            for n,(step,_)in enumerate(sets):
                for gap in (1,3):
                    yield [0,i,step,gap],extract(buf[:,rev[n]],ends,gap)


def solar(root,index):
    folder=root/"Solar"
    m,index["Solar"]=audited(folder)
    for i,key in enumerate(S.NAMES):
        for h in S.HEIGHTS:
            a=np.stack([np.load(folder/f"{key}_{j}_{h}.npy",allow_pickle=False)
                        for j in S.SHOTS])
            assert a.shape==(7,500,500)
            for x in (50,150,250,350,450):
                for y in (50,150,250,350,450):
                    for step in (1,2,4):
                        u,v=x+step*(X-10),y+step*(Y-10)
                        for end in (4,5,6):
                            yield [i,h,step,end],extract(a[:,v,u],np.array([end]),1)


def create(home,key):
    index={}
    source=home/"measured46"
    gen=dict(Room=room,Plate=plate,Solar=solar)[key]
    arrays=[]
    columns=[]
    for row,v in gen(source,index):
        assert np.isfinite(v).all()
        arrays.append(v)
        columns.extend([row]*len(v))
    a=np.concatenate(arrays)
    n=COUNTS[key]
    assert a.shape==(n,5,len(COORD)) and len(columns)==n
    # Subtract in the native signal precision before downcasting.
    x=a[:,:,:-16].astype("<f4")
    y=(a[:,-1,-16:]-a[:,-2,-16:]).astype("<f4")
    m=np.asarray(columns,dtype="<i4")
    C.subset(x,y,m)
    inputs=C.pack(home/(key+"Inputs.zip"),dict(x=x))
    labels=C.pack(home/(key+"Labels.zip"),dict(y=y,meta=m))
    doc=dict(inputs=inputs,labels=labels,archive=key,rows=n,index=index)
    R.put(home/(key+"Fields.json"),R.encode(doc))
    print("sealed",key,n,R.pin(doc),flush=True)
    return doc


if __name__=="__main__":
    import sys
    create(Path(sys.argv[1]),sys.argv[2])
