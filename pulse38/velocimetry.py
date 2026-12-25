"""External thermal-convection velocities. Metadata and signal reads are separate."""
import io
import numpy as np
import h5py
from inverse29 import sampling as S
from observatory.h15.ranges import request,sha

URL="https://zenodo.org/api/records/16793826/files/RBC.mat/content"
SIZE=24325265437
RA=("9o4E5","2o0E6","5o5E6")
TIMES=512+np.arange(19)*1024
SPANS=(1,3,6)
WIDTH=(160,80,40)


class Blocks(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.meta={}
        self.slabs=[]
        self.log=[]

    def seek(self,k,whence=0):
        if whence==2:return super().seek(SIZE+k)
        return super().seek(k,whence)

    def readinto(self,v):
        at=self.tell()
        n=len(v)
        assert at>=0 and at+n<=SIZE and n<2**20
        while True:
            for off,b in self.slabs:
                if off<=at and at+n<=off+len(b):
                    v[:]=b[at-off:at-off+n]
                    self.seek(n,1)
                    return n
            if n<=4096:
                if (at,n)not in self.meta:
                    b=request(URL,at,n,SIZE)[0]
                    self.meta[at,n]=b
                    self.log.append((at,n,sha(b)))
                v[:]=self.meta[at,n]
                self.seek(n,1)
                return n
            # One window requires at most 37 consecutive snapshots.
            # Reuse nearby compressed storage but never expose it to a fit.
            nread=min(3470000,SIZE-at)
            b=request(URL,at,nread,SIZE)[0]
            self.log.append((at,nread,sha(b)))
            self.slabs=[(at,b)]+self.slabs[:3]


def project(a,width):
    assert a.shape[-2:]==(208,174) and width in WIDTH
    i,j=104-width//2,87-width//2
    p=a[...,i:i+width,j:j+width].astype("f8")
    u=width//20
    b=p.reshape(p.shape[:-2]+(20,u,20,u))
    finite=np.isfinite(b)
    n=finite.sum((-3,-1))
    if n.min()<=0:raise ValueError("missing full cell")
    out=np.where(finite,b,0.).sum((-3,-1))/n
    return out.astype("f4"),int(finite.size-finite.sum())


def reserve(root):
    stream=Blocks()
    with h5py.File(stream,"r")as f:
        x,y=f["x"][:],f["y"][:]
        assert x.shape==y.shape==(208,174)
        assert (x==x[:,:1]).all() and (y==y[:1,:]).all()
        dx,dy=np.diff(x[:,0]),np.diff(y[0,:])
        assert np.allclose(dx,.03374428)and np.allclose(dy,.03374428)
        for r in RA:
            field=f["w_"+r]
            assert field.shape==(20000,208,174)and field.chunks==(1,69,174)
            for k,t in enumerate(TIMES):
                key="Piv"+r+f"t{k:02}"
                if S.saved(root,key):continue
                time=t+np.array(SPANS)[:,None]*np.arange(-4,3)
                start,stop=int(time.min()),int(time.max())+1
                block=field[start:stop]
                assert len(block)==37 and block.dtype==np.dtype("<f4")
                data=[]
                ids=[]
                missing=[]
                for width in WIDTH:
                    part,count=project(block[time-start],width)
                    data.append(part)
                    ids.extend(f"{key}_{width}_{dt}"for dt in SPANS)
                    missing.append(count)
                # Save reproducible hashes of the requested uncompressed
                # interval too. The range cache varies after an interrupted run.
                live=[(a,n,h)for a,n,h in stream.log if n<=4096 or
                      a in {i for i,b in stream.slabs}]
                S.deposit(root,key,np.concatenate(data),ids,np.tile(time,(3,1)),group=r,
                          begin=start,end=stop,readout=sha(block.tobytes()),ranges=live,
                          xy=[sha(v.tobytes())for v in (x,y)],source=URL,missing=missing)
                print("sealed",key,len(ids),"missing",missing,"ranges",len(stream.log),flush=True)


def check():
    g=np.indices((208,174))
    v=(g[0]*174+g[1]).astype("f4")
    for width in WIDTH:
        q=np.tile(v,(7,1,1))
        x,y=(np.arange(width)+b-width//2 for b in (104,87))
        out,missing=project(q,width)
        f=width//20
        expected=x.reshape(20,f).mean(1)[:,None]*174+y.reshape(20,f).mean(1)
        assert not missing and np.array_equal(out,np.broadcast_to(expected,(7,20,20)))
        q[4,x[0],y[0]]=np.nan
        assert project(q,width)[1]==1
        q[4,x[:f,None],y[None,:f]]=np.nan
        try:project(q,width)
        except ValueError:pass
        else:raise AssertionError("empty cell")
    assert TIMES[-1]+2*max(SPANS)<20000
    print("disjoint binning and missing sites checked")
