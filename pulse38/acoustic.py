"""Curator for the new room recordings and the held simulated rooms."""
from concurrent.futures import ThreadPoolExecutor
import io
import numpy as np
import h5py
from scipy.signal import firwin
from observatory.h15.ranges import request,sha
from inverse29 import sampling as S
from reach33 import rooms as A


MESH="https://zenodo.org/api/records/17051811/files/A_ir_16k_sp{}.h5/content"
TOTAL=1019133752
SHAPE=(26,51,48,4000)
Z=(6,12,19)
ORIGINS=((0,0),(28,0),(0,31),(28,31),(14,15))
STRIDES=(1,2,4)
CUTS=96+8*np.arange(32)


def check(url):
    # Only file metadata and positions, never the first response.
    p=1018369144
    h=request(url,0,1144,TOTAL)[0]
    t=request(url,p,TOTAL-p,TOTAL)[0]
    class Index(io.BytesIO):
        def seek(self,k,whence=0):
            if whence==2:return super().seek(TOTAL+k)
            return super().seek(k,whence)
        def readinto(self,v):
            if self.tell()+len(v)<=1536:return super().readinto(v)
            assert self.tell()>=p
            off=self.tell()-p
            v[:]=t[off:off+len(v)]
            self.seek(len(v),1)
            return len(v)
    with h5py.File(Index(h+bytes(1536-len(h))),"r")as f:
        assert f.attrs["fs"].item()==16000 and f.attrs["c"].item()==340
        assert tuple(f.attrs["grid_dimensions"])==(48,51,26)
        pos=f["grid"][:].T
        assert pos.shape==(63648,3)
        np.testing.assert_allclose(pos,np.indices(SHAPE[:3])[::-1].reshape(3,-1).T*.02,
                                   atol=1.e-6,rtol=0.)
        rir=f["rir"]
        assert rir.shape==(63648,4000)and rir.dtype==np.dtype("<f4")
        assert rir.chunks is None and rir.id.get_offset()==1144
        return dict(header=sha(h),tail=sha(t),source=f.attrs["sp_pos"].tolist())


def plane(url,z,workers=1):
    n=4*int(np.prod(SHAPE[1:]))
    start=1144+n*z
    width=3840000
    # HDF5 byte ranges in the same order as grid[:,j]. Only the
    # requested plane exists transiently in memory.
    def get(i):
        c=min(n-i,width)
        a=request(url,start+i,c,TOTAL)[0]
        return a,(start+i,c,sha(a))
    with ThreadPoolExecutor(workers)as pool:
        raw,meta=zip(*pool.map(get,range(0,n,width)))
    q=np.frombuffer(b"".join(raw),"<f4").reshape(SHAPE[1:])
    assert np.isfinite(q).all() and q.shape==(51,48,4000)
    return q,meta


def reduce_plane(v):
    taps=17
    a=firwin(taps,2800,fs=16000,window="hann")
    times=CUTS[None,:,None]+np.array(STRIDES)[:,None,None]*np.arange(-4,3)
    t=times[...,None]-np.arange(taps)
    assert t.min()>=0 and t.max()<4000 and abs(a.sum()-1.)<1.e-10
    out=[]
    for x,y in ORIGINS:
        q=v[y+A.J,x+A.I,:]
        p=q[:,t]@a
        b=np.zeros((3,32,7,20,20),np.float32)
        b[...,A.I,A.J]=np.moveaxis(p,0,-1)
        out.append(b)
    return np.asarray(out).reshape(-1,7,20,20),np.tile(times.reshape(-1,7),(len(out),1))


def measured(root,workers=1):
    for i in range(1,5):
        url=MESH.format(i)
        for z in Z:
            key=f"Air{i}z{z:02}"
            if S.saved(root,key):continue
            meta=check(url)
            q,log=plane(url,z,workers)
            data,time=reduce_plane(q)
            names=[f"{key}_{p}_{dt}_{j}"for p in range(len(ORIGINS))for dt in STRIDES for j in range(32)]
            assert len(data)==len(names)==480
            S.deposit(root,key,data,names,time,origin=url,positions=meta,group="Air",ranges=log)
            del data,q
            print("sealed",key,len(names),flush=True)


def simulated(work,workers=2):
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(lambda i:A.room(work/"held",work/"scratch",i),range(32,64)))
