"""Curator for H53 public panels. Header validation and numeric fetch are separate."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor,as_completed
import time,sys,io
from pathlib import Path
import numpy as np
import h5py
from observatory.h15.ranges import request
from observatory.h15 import acoustic as A
from observatory.h18 import smoke as S
from .catalogue import NAMES, GASES, GAS_EPISODES, GRID
from .archive import put, get, sha, stamp, assemble, saved, save_trajectory

PUBLIC=tuple(n for n in NAMES if n!="Layer")
EULER=("https://huggingface.co/datasets/polymathic-ai/euler_multi_quadrants_openBC/"
       "resolve/84e3eb65faf286533714295515caf9b99b4717a7/data/test/euler_multi_quadrants_openBC_gamma_")
SWE=("https://huggingface.co/datasets/polymathic-ai/planetswe/"
     "resolve/33eabc3e7e33454644ce5c10aee76b2e22605abd/data/")


@dataclass(frozen=True)
class File:
    panel:str
    index:int
    url:str
    key:str
    total:int
    offset:int
    rows:int
    samples:int
    first:int
    dtype:str="<f4"

    @property
    def frame(self):
        return int(np.prod(GRID[self.panel])*np.dtype(self.dtype).itemsize)

    @property
    def outside(self):
        return self.offset+self.frame*self.rows*self.samples

    def records(self):
        if self.panel=="Inclusion":return range(1,100,2)
        if self.panel=="Buoyant":return range(8,24)
        if self.panel=="Euler":return range(GAS_EPISODES)
        return range(self.rows)


def files():
    def w(name,fam,k):
        return File(name,k,A.url(fam,k,"train"),"t0_fields/pressure",8111783936,50331648,100,102,46)
    yield w("Inclusion","inclusions",24)
    yield w("Inclusion","inclusions",25)
    yield w("Interface","discontinuous",12)
    for i,k in enumerate(S.ITEMS):
        yield File("Buoyant",i,S.url(k),"test/u",S.TOTAL,5384,32,56,25,"<f8")
    for i,g in enumerate(GASES):
        yield File("Euler",i,EULER+g+"_chunk_0.hdf5","t0_fields/density",
                   21181261748,22452,40,101,44)
    for i in range(40):
        split="train"if i<32 else ("valid"if i<36 else "test")
        yield File("Planet",i,SWE+f"{split}/planetswe_IC{i:02d}_s1.hdf5",
                   "t0_fields/height",1602224128,16777216,1,1008,398)


def jobs(name):
    i=0
    for f in files():
        if f.panel!=name:continue
        for j in f.records():
            unit=(f.index if name in ("Buoyant","Planet") else j if name=="Euler"else i)
            yield f,j,i,unit
            i+=1


def header_path(root,f):
    return root/"headers"/f"{f.panel}{f.index}.json"


class Header(io.RawIOBase):
    def __init__(self,f):
        self.f=f
        self.pos=0
        self.blobs={}
        n=min(65536,f.offset)
        self.head=request(f.url,0,n,f.total)[0]

    def seek(self,off,mode=0):
        self.pos=(0,self.pos,self.f.total)[mode]+off
        return self.pos

    def tell(self):return self.pos

    def readinto(self,b):
        s,n=self.pos,len(b)
        f=self.f
        if s+n<=len(self.head):v=self.head[s:s+n]
        elif s<f.offset<s+n and f.offset==len(self.head):
            # The HDF5 object-header cache can prefetch into the first
            # field. Supply padding, never retrieve the overlapping values.
            v=self.head[s:].ljust(n,b"\0")
        else:
            if n>65536 or not (s+n<=f.offset or s>=f.outside):
                raise ValueError(("unsafe metadata range",f.panel,s,n))
            if (s,n)not in self.blobs:self.blobs[s,n]=request(f.url,s,n,f.total)[0]
            v=self.blobs[s,n]
        b[:]=v
        self.pos+=n
        return n


def inspect(root,f):
    path=header_path(root,f)
    if path.is_file():
        q=get(path)
        assert q["file"]==vars(f)
        return q
    raw=Header(f)
    with h5py.File(raw,"r",page_buf_size=0)as z:
        a=z[f.key]
        assert a.id.get_offset()==f.offset and not a.chunks and a.dtype.str==f.dtype
        assert a.shape==(f.rows,f.samples,*GRID[f.panel])
        if f.panel=="Buoyant":
            t=z["test/t"][:]
            assert np.all(t==t[:1])
            t=t[0]
            b=z["test/buo_y"][:]
            assert (b==b.flat[0]).all()and round(float(b.flat[0]),5)==float(S.ITEMS[f.index].split("_")[-1])
        else:t=z["dimensions/time"][:]
        assert t.shape==(f.samples,) and np.all(np.diff(t)>0.)
    entry=dict(file=vars(f),header=sha(raw.head),clock=t.tolist(),
               ranges=[[s,n,sha(b)]for(s,n),b in sorted(raw.blobs.items())])
    put(path,entry)
    return entry


def metadata(root,workers=4):
    failed=[]
    with ThreadPoolExecutor(workers)as pool:
        future={pool.submit(inspect,root,f):f for f in files()}
        for i,q in enumerate(as_completed(future)):
            f=future[q]
            try:q.result()
            except Exception as e:
                print("metadata failure",f.panel,f.index,type(e).__name__,str(e)[:140],flush=True)
                failed.append(f)
            if i%12==11:print("checked",i+1,len(failed),flush=True)
    if failed:raise ValueError(("headers",len(failed)))
    manifest=[inspect(root,f)for f in files()]
    put(root/"metadata.json",manifest)
    return stamp(root/"metadata.json")


def retrieve(root,f,j,job,unit):
    prev=saved(root,f.panel,job)
    if prev:
        assert prev["proof"]["url"]==f.url and prev["proof"]["episode"]==j
        return prev
    meta=get(header_path(root,f))
    assert meta["file"]==vars(f)
    base=f.offset+f.frame*f.samples*j
    def pull(first,count):
        try:return request(f.url,base+first*f.frame,count*f.frame,f.total,tries=4)[0]
        except OSError:
            if count==1:raise
            h=count//2
            return pull(first,h)+pull(first+h,count-h)
    initial=pull(0,1)
    block=pull(f.first,11)
    clock=np.asarray(meta["clock"][f.first:f.first+11])
    x=np.frombuffer(block,f.dtype).reshape(11,*GRID[f.panel])
    return save_trajectory(root,f.panel,[(x,clock)],unit,job,
                           dict(episode=j,base=base,url=f.url,initial=sha(initial),
                                first=f.first,frames=sha(block),clock=clock.tolist(),
                                metadata=stamp(header_path(root,f))))


def collect(root,name,workers=5):
    schedule=list(jobs(name))
    failed=[]
    start=time.monotonic()
    with ThreadPoolExecutor(workers)as pool:
        alljobs={pool.submit(retrieve,root,*item):item for item in schedule}
        for k,task in enumerate(as_completed(alljobs)):
            try:task.result()
            except Exception as e:
                f,j,_,_=alljobs[task]
                print("range failure",f.panel,f.index,j,type(e).__name__,str(e)[:120],flush=True)
                failed.append(task)
            if k%10==9:print(name,k+1,len(schedule),len(failed),round(time.monotonic()-start,1),flush=True)
    if failed:raise RuntimeError(("retry incomplete range sets",name,len(failed)))
    return assemble(root,name,len(schedule))


if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]=="headers":print(metadata(root))
    else:
        for name in sys.argv[2:]:
            assert name in PUBLIC
            print(collect(root,name)["records"])
