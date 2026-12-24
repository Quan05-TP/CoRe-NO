"""Cache only the chosen DNS member and verify the data before use."""
from pathlib import Path
import sys,struct,zlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from observatory.h15.ranges import sha,put,write,request
from transfer24.archive import masked,save
URL="https://zenodo.org/records/13353273/files/solver.zip?download=1"
TOTAL=735293710
OFFSET=30286
COMPRESSED=116789148
SIZE=135843968
CHECK=2918738845
NAME="solver/fortran_data/filtered_DNS/T.npy"
BLOCK=2**21
STRESS="FilterDNS"


def collect(root,n):
    base=root/"dns25"
    idx=list(range(0,COMPRESSED+1024,BLOCK))
    def get(i):
        f=base/"buf"/f"{i}.raw"
        size=min(COMPRESSED+1024-i,BLOCK)
        if not f.exists():
            b=request(URL,OFFSET+i,size,TOTAL)[0]
            put(f,b)
        if f.stat().st_size!=size:
            raise ValueError("range")
        return f
    with ThreadPoolExecutor(n)as pool:
        for i,_ in enumerate(pool.map(get,idx)):
            if i%8==0:
                print("chunk",i,len(idx),flush=True)
    f=base/"filtered.npy"
    tmp=base/"partial.npy"
    d=zlib.decompressobj(-15)
    crc=0
    rem=COMPRESSED
    chunks=[]
    with tmp.open("wb") as out:
        for i in idx:
            b=get(i).read_bytes()
            chunks.append([i,len(b),sha(b)])
            if not i:
                m=struct.unpack_from("<4s5H3I2H",b)
                if m[0]!=b"PK\x03\x04" or m[3]!=8 or b[30:30+m[-2]].decode()!=NAME:
                    raise ValueError("header")
                b=b[30+sum(m[-2:]):]
            z=b[:rem]
            rem-=len(z)
            raw=d.decompress(z,min(2**25,SIZE-out.tell()+1))
            if d.unconsumed_tail or d.unused_data or len(raw)+out.tell()>SIZE:
                raise ValueError("overflow")
            crc=zlib.crc32(raw,crc)
            out.write(raw)
    if not d.eof or rem or crc!=CHECK or tmp.stat().st_size!=SIZE:
        raise ValueError("payload")
    tmp.replace(f)
    write(base/"range.json",chunks)
    return f


def downsample(raw):
    def pool(n):
        bins=((2*np.arange(n)+1)*10)//n
        a=(np.arange(20)[:,None]==bins[None]).astype(float)
        if not np.all(a.sum(0)==1)or np.any(a.sum(1)==0):
            raise ValueError("support")
        return a/a.sum(1,keepdims=True)
    return pool(64)@raw.transpose(2,1,0)@pool(33).T


def compose(root,path):
    a=np.load(path,allow_pickle=False,mmap_mode="r")
    if a.shape!=(33,64,8040)or a.dtype.str!="<f8":
        raise ValueError("layout")
    checks=[]
    for k in range(0,8040,120):
        w=a[:,:,k:k+120]
        if not np.isfinite(w).all():
            raise ValueError("nonfinite")
        checks.append([float(w[0].mean()),float(w[-1].mean())])
    if np.max(np.abs(np.array(checks)-np.array([1.,0.])))>.1:
        raise ValueError(("orientation",checks[:2]))
    v=downsample(a)
    if v.shape!=(8040,20,20):
        raise ValueError("shape")
    x,y=masked(v.reshape(536,15,20,20))
    dis=v[:,:,:4].reshape(8040,-1)
    before=np.sqrt(np.mean((dis[1:]-dis[:-1])**2,1))
    after=np.sqrt(np.mean((dis[:-71]-dis[71:])**2,1))
    check=dict(short=np.percentile(before,[0,50,90,99,100]).tolist(),
               lagged=np.percentile(after,[0,50,90,99,100]).tolist(),
               repeats=int((before==0.).sum()),worst=(np.argsort(-before)[:10]+1).tolist())
    save(root/"sealed",STRESS,0,x,y,boundary=checks,order=check,crc=CHECK,
         initial=sha(a[:,:,0].tobytes()))
    print("covered",len(x),check,flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    n=int(sys.argv[2])
    path=collect(root,n)
    compose(root,path)
