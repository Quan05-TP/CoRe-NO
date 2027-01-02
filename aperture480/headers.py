"""Read-only inspection of metadata and a training example via fileobj or local files."""
from pathlib import Path
import io, os, sys
import numpy as np
import h5py
from fetch import read_part,FILES

class Release(io.RawIOBase):
    def __init__(self,name,limit=190):
        self.file=name
        self.n=FILES[name][0]
        self.pos=0
        self.block=1<<18
        self.cache={}
        self.limit=limit
    def seek(self,i,whence=0):
        self.pos=i+(0,self.pos,self.n)[whence]
        return self.pos
    def tell(self):
        return self.pos
    def readinto(self,b):
        n=0
        while n<len(b) and self.pos<self.n:
            offset=self.pos%self.block
            addr=self.pos-offset
            if addr not in self.cache:
                if len(self.cache)>=self.limit:
                    raise IOError("probe byte limit")
                self.cache[addr]=read_part(self.file,addr,min(self.n,addr+self.block))
            num=min(len(b)-n,self.block-offset,self.n-self.pos)
            b[n:n+num]=self.cache[addr][offset:offset+num]
            self.pos+=num
            n+=num
        return n

def show(path,release):
    p=path/release
    obj=p if p.is_file() else Release(release)
    print(release)
    with h5py.File(obj) as f:
        keys=list(f.keys())
        print(keys)
        for k in keys:
            if k not in ('sliceID','vc,ss32_raw','vc,ss32_BP','ms,ss32_raw','ms,ss32_BP','sc,ss32_raw','sc,ss32_BP','ground_truth','vc_BP','ms_BP','sc_BP','patientID','labels'):continue
            d=f[k]
            print(k,d.shape,d.dtype,d.chunks,d.compression,flush=True)
        if 'patientID' in f:
            pids=f['patientID'][:]
            ix=np.flatnonzero(pids==np.unique(pids)[0])[0]
            print('subject counts',np.unique(pids,return_counts=True)[1])
        else: ix=0
        for k in keys:
            if k not in ('vc,ss32_raw','vc,ss32_BP','ms,ss32_raw','ms,ss32_BP','sc,ss32_raw','sc,ss32_BP','ground_truth','vc_BP','ms_BP','sc_BP'):continue
            x=f[k][ix]
            print('training',k,'q',np.percentile(x,[0,5,50,95,100]),'std',x.std(),flush=True)
            if k.endswith('_raw'):
                p=np.linalg.norm(x,axis=0)
                sel=np.where(p>0)[0]
                print('live',len(sel),sel[:36],'rank',np.linalg.matrix_rank(x, tol=p.max()*1e-4),'top curv',np.sort(np.argsort(np.linalg.norm(np.diff(x,n=2,axis=1),axis=0))[-32:]+1),flush=True)
                print('first',np.round(p[:24]/p.max(),3),'temporal',np.argmax(np.linalg.norm(x,axis=1)))
    if isinstance(obj,Release):print('read MB',len(obj.cache))
if __name__=='__main__':
    show(Path(sys.argv[1]),sys.argv[2])
