"""Read only 128 starts per pressure family, using checked remote byte ranges."""
from pathlib import Path
import io,sys,hashlib
import requests
import numpy as np
from interval46 import acquire as A
from design43 import records as R
from . import extra as E


SOURCES={
    "Wave-Layer":("8610cab8855aef5fcd59b39da53b475fed603bab",21,4827215552),
    "Wave-Gauss":("d0eadc49f9a589e2b9bda7b0d51736ccf91cadd6",16,3677884160),
}
ROWS=128


class RangeFile(io.RawIOBase):
    # Cache is in RAM. No copy of the source field is saved to the workstation.
    def __init__(self,session,key):
        self.key=key
        sha,self.nt,self.n=SOURCES[key]
        self.url="https://huggingface.co/datasets/camlab-ethz/"+key+"/resolve/"+sha+"/solution_1.nc"
        self.page=2**23
        self.s=session
        self.pos=0
        self.pages={}

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos

    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.n)[whence]+offset
        assert self.pos>=0
        return self.pos

    def readinto(self,v):
        n=min(len(v),max(self.n-self.pos,0))
        used=0
        while used<n:
            key,off=divmod(self.pos,self.page)
            if key not in self.pages:
                start=key*self.page
                end=min(start+self.page,self.n)
                if len(self.pages)>=58:raise MemoryError("unexpected chunk scatter")
                data,size=A.request(self.s,self.url,start,end)
                assert size==self.n and len(data)==end-start
                self.pages[key]=data
                print("block",self.key,key,len(self.pages),flush=True)
            a=self.pages[key]
            k=min(n-used,len(a)-off)
            assert k>0
            v[used:used+k]=a[off:off+k]
            self.pos+=k
            used+=k
        return n


def pick(t):
    assert t.ndim==3 and t.shape[1:]==(128,128)
    x,y=E.SITES.T-10
    for stop in (8,14):
        for stride in (1,3):
            for i in (40,88):
                for j in (40,88):
                    a=t[stop-4:stop+1,i+stride*x,j+stride*y]
                    assert a.shape==(5,len(x))
                    yield a


def run(k,j):
    import h5py
    data=[]
    ids=[]
    meta=[]
    with requests.Session()as sess:
        a=RangeFile(sess,k)
        with h5py.File(a,"r")as h:
            t=h["solution"]
            assert t.shape==(3504,a.nt,128,128)and t.dtype.str=="<f4"
            assert t.chunks==(1,1,128,128)and not t.compression
            for i in range(ROWS):
                w=t[i,:15]
                assert np.isfinite(w).all()
                ids.append(R.sha(w[0].tobytes()))
                data.append(np.stack(list(pick(w))))
                meta.extend([j,3504+i,s,end]for end in (8,14)for s in (1,3)for _ in range(4))
        src=dict(url=a.url,n=a.n,initial=ids,pages={str(q):R.sha(b)for q,b in a.pages.items()})
        assert len(set(ids))==ROWS
        print("source",k,len(ids),R.pin(src),flush=True)
    return data,meta,src


def prepare(home):
    from concurrent.futures import ThreadPoolExecutor
    blocks=[]
    rows=[]
    src={}
    with ThreadPoolExecutor(max_workers=2)as ex:
        items=[(k,ex.submit(run,k,j))for j,k in enumerate(SOURCES)]
        for k,item in items:
            a,b,h=item.result()
            blocks+=a
            rows+=b
            src[k]=h
    assert len(rows)==4096
    print("shared initial fields",len(set.intersection(*(set(m["initial"])for m in src.values()))))
    E.separate(home,"Pressure",blocks,rows,src)


if __name__=="__main__":prepare(Path(sys.argv[1]).resolve())
