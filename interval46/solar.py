"""Read seven published CO5BOLD cubes by ranges, preserving the native times."""
from pathlib import Path
import hashlib,io,json,os
import h5py
import requests
import numpy as np
from .acquire import request,checksum

ROOT="https://rgw.cscs.ch/cscs:cscs-lts-741ce008-0014-4966-beed-fa1775a436e9/modelb/v3diff/magnetic/"
SHOTS=(0,5,10,15,20,25,29)
HEIGHTS=(20,65,100,145,179)
SIZE=3203639272
NAMES=("ei","v3")
TIMES=(21041.851506383588,57144.47223874197,93815.27626593961,
       132893.8888630333,156204.53542595435,182460.73765119325,209468.04389055268)


def coordinates(session,url,i):
    def read(a,b):
        raw,total=request(session,url,a,b)
        assert total==SIZE
        return raw
    # Metadata span two ends of each HDF5. No need to pull 22 GB.
    class File(io.RawIOBase):
        pos=0
        cache={}
        def tell(self):return self.pos
        def seek(self,p,whence=0):
            self.pos=p+(0,self.pos,SIZE)[whence]
            return self.pos
        def read(self,n=-1):
            assert 0<n<=2**20
            a=self.pos
            b=min(a+n,SIZE)
            begin=a//2**18
            last=(b-1)//2**18
            for j in range(begin,last+1):
                if j not in self.cache:
                    self.cache[j]=read(j*2**18,min((j+1)*2**18,SIZE))
            self.pos=b
            return b''.join(self.cache[j]for j in range(begin,last+1))[a%2**18:][:b-a]
        def readinto(self,buf):
            v=self.read(len(buf))
            buf[:len(v)]=v
            return len(v)
    obj=File()
    result={}
    with h5py.File(obj,"r")as f:
        g=f["data/000000/box"]
        assert abs(g["time"][()]-TIMES[i])<1.e-5
        for a in range(1,4):
            np.testing.assert_allclose(np.diff(g["xc"+str(a)][:]),1200000.)
        for key in NAMES:
            a=g[key]
            assert a.shape==(200,500,500)and a.chunks is None and a.dtype.itemsize==8
            result[key]=[a.id.get_offset(),a.dtype.str]
    return result


def collect(root):
    root.mkdir(exist_ok=True,parents=True)
    record={}
    with requests.Session()as session:
        for i,idx in enumerate(SHOTS):
            url=ROOT+str(idx)+"/rhd.end.h5"
            info=coordinates(session,url,i)
            for key in NAMES:
                offset,dtype=info[key]
                for h in HEIGHTS:
                    a=offset+h*2000000
                    b=a+2000000
                    p=root/f"{key}_{idx}_{h}.npy"
                    if not p.is_file():
                        block,total=request(session,url,a,b)
                        assert total==SIZE
                        u=np.frombuffer(block,dtype).reshape(500,500)
                        assert np.isfinite(u).all()
                        with p.with_suffix(".partial").open("wb")as f:np.save(f,u,allow_pickle=False)
                        os.replace(p.with_suffix(".partial"),p)
                    q=np.load(p,allow_pickle=False)
                    assert q.dtype.str==dtype and q.shape==(500,500)and np.isfinite(q).all()
                    record[p.name]=dict(url=url,offset=a,size=b-a,time=TIMES[i],
                              body=hashlib.sha256(q.tobytes()).hexdigest(),sha=checksum(p))
            print("snapshot",idx,len(record),flush=True)
    p=root/"checks.json"
    data=json.dumps(record,sort_keys=True,separators=(",",":")).encode()
    if p.exists():assert p.read_bytes()==data
    else:
        with p.open("xb")as f:f.write(data)
    print("verified Solar",checksum(p),len(record),flush=True)


if __name__=="__main__":
    import sys
    collect(Path(sys.argv[1]))
