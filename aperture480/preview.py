"""Read-only training-prefix inspection. Verify each complete block before use.

When the fetch is in progress, do not return a single byte from an unwritten
or unverified extent. No missing blocks are filled with synthetic values.
"""
from pathlib import Path
import io,sys,os
import numpy as np,h5py
from fetch import FILES,BLOCK,sha,read_part
from stage import TASK,keys,norm,put

class Partial(io.RawIOBase):
    def __init__(self,src):
        self.name=src.name
        self.buffer={}
        self.n=FILES[src.name][0]
        self.pos=0
        self.p=src.with_suffix('.part').open('rb')
        self.done=set()
        self.blocks={}
        for line in src.with_suffix('.ranges').read_text().splitlines():
            a=line.split()
            if len(a)==3 and len(a[2])==64:self.blocks[int(a[0])]=(int(a[1]),a[2])
    def tell(self):return self.pos
    def seek(self,i,whence=0):
        self.pos=i+(0,self.pos,self.n)[whence]
        return self.pos
    def readinto(self,buf):
        end=min(self.n,self.pos+len(buf))
        for j in range(self.pos//BLOCK,(end+BLOCK-1)//BLOCK):
            s=j*BLOCK
            if s not in self.blocks:
                # HDF5's index can be near EOF. Use a small, read-only,
                # ETag-pinned block cache separate from the full transfer.
                n=2<<20
                body=[]
                pos=self.pos
                while pos<end:
                    base=pos//n*n
                    if base not in self.buffer:
                        if len(self.buffer)>=350:raise IOError(('prefix budget',base))
                        self.buffer[base]=read_part(self.name,base,min(self.n,base+n))
                    b=self.buffer[base][pos-base:min(n,end-base)]
                    body.append(b)
                    pos+=len(b)
                t=b''.join(body)
                buf[:len(t)]=t
                self.pos=end
                return len(t)
            if s not in self.done:
                stop,h=self.blocks[s]
                assert sha(os.pread(self.p.fileno(),stop-s,s))==h
                self.done.add(s)
        b=os.pread(self.p.fileno(),end-self.pos,self.pos)
        buf[:len(b)]=b
        self.pos+=len(b)
        return len(b)

def inspect(task,limit):
    assert task in ('sm','sv') and limit<=14000
    path=Path('raw')/TASK[task][0]
    partial=Partial(path)if not path.exists()else path
    with h5py.File(partial,'r') as f:
        out=Path('preview')/task
        out.mkdir(exist_ok=True,parents=True)
        for name,k in ([] if limit else keys(task).items()):
            d=f[k]
            try:
                offsets=[d.id.get_chunk_info_by_coord((j,0,0)).byte_offset//BLOCK
                        for j in (0,256,1024,2048,4096,8192,13999)]
                print(task,k,offsets,flush=True)
            except Exception as e:print(task,k,str(e),flush=True)
            try:
                sample=d[1]
                if name=='signal':
                    x=d[:32,:,::d.shape[-1]//32].transpose(0,2,1).copy()
                    p=(np.abs(np.fft.rfft(x))**2).mean(axis=(0,1))
                    print('spectra',task,np.searchsorted(np.cumsum(p)/p.sum(),[.01,.1,.5,.9,.95,.99,.999]),p.argmax())
            except Exception as e:print('missing',str(e),flush=True)
        if limit:
            for name in ('pressure','signal','sparse','dense'):
                k=keys(task)[name]
                result=[]
                j=-1
                try:
                    d=f[k]
                    if d.chunks and hasattr(d.id,'get_chunk_info_by_coord'):
                        print('field',name,d.shape,flush=True)
                    for j in range(limit):
                        u=d[j]
                        if name=='signal':u=u[:,::u.shape[-1]//32].T.copy()
                        elif name in ('sparse','dense'):u=norm(u)
                        assert np.isfinite(u).all()
                        result.append(u)
                    p=out/(name+'.npy')
                    data=np.stack(result)
                    if not p.exists():np.save(p,data)
                    else:assert np.array_equal(np.load(p,mmap_mode='r'),data)
                    print('stored',task,name,data.shape,flush=True)
                except IOError as e:print('not ready',name,j,str(e),flush=True)

if __name__=='__main__':inspect(sys.argv[1],int(sys.argv[2]))
