"""Rayleigh–Bénard DNS from Markmann et al., Oceananigans.jl, MIT.

https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno
Use HDF5 metadata, never guessed offsets or full multi-GB files.
"""
from pathlib import Path
import time,io,json,argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import h5py
from .ranges import sha,write,put,request,read,npfile
REVISION="78f934a62388e5548a33792b10a9d187fcd538b3"
REPO="https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno/resolve/"+REVISION
RA=(10000,30000,100000,300000,1000000,3000000,10000000)

class Index(io.RawIOBase):
    """Seekable cached HDF5 metadata. Does not read through a gap."""
    def __init__(self,root,ra,part):
        self.folder=root/"index"/part/str(ra)
        self.url=f"{REPO}/2D/{part}/ra{ra}.h5"
        self.size=None
        self.pos=0
        self.calls=0
        self.page(0)
    def seek(self,off,whence=0):
        self.pos=off+(0,self.pos,self.size)[whence]
        return self.pos
    def tell(self):
        return self.pos
    def page(self,at):
        file=self.folder/f"{at}.npz"
        if file.exists():
            record=read(file)
            raw=record["b"].tobytes()
            total=int(record["size"])
            if str(record["url"])!=self.url or sha(raw)!=str(record["sha"]):
                raise ValueError("cache")
        else:
            raw,total=request(self.url,at,131072 if at==0 else min(self.size-at,12288),self.size)
            self.calls+=1
            npfile(file,b=np.frombuffer(raw,"u1"),size=total,sha=sha(raw),url=self.url)
        if self.size is not None and total!=self.size:raise ValueError("index")
        self.size=total
        return raw
    def readinto(self,view):
        n=len(view)
        p=self.pos
        at=0 if p<131072 else p
        raw=self.page(at)[p-at:p-at+n]
        if len(raw)!=n:raise ValueError("header")
        view[:]=raw
        self.pos+=n
        return n

def locate(root,part,ra,episode,t0=500):
    f=Index(root,ra,part)
    rows=[]
    with h5py.File(f,"r") as h:
        z=h[f"states{episode}"]
        if (z.shape!=(1000,5,64,96) or z.chunks!=(1,5,64,96) or
                z.compression!="gzip" or z.dtype.str!="<f4" or z.shuffle or z.fletcher32):
            raise ValueError("unexpected state archive")
        for t in [0,*range(t0-40,t0+3)]:
            chunk=z.id.get_chunk_info_by_coord((t,0,0,0))
            if tuple(chunk.chunk_offset)!=(t,0,0,0) or chunk.filter_mask!=0:raise ValueError("filter")
            rows.append([t,chunk.byte_offset,chunk.size])
    record=dict(url=f.url,ra=ra,episode=episode,split=part,total=f.size,chunks=rows)
    write(root/"meta"/part/str(ra)/(str(episode)+".json"),record)
    return record,f.calls


# The tested writer stores one GZIP stream per frame, interleaving episodes.
# Follow only the HDF5 v1 chunk tree nodes for the requested frame numbers.
def tree(b,level):
    import struct
    if b[:6]!=b"TREE"+bytes([1,level]):
        raise ValueError("HDF5 chunk tree")
    n=int.from_bytes(b[6:8],"little")
    if not 1<=n<=64:
        raise ValueError("HDF5 child count")
    rows=[]
    for j in range(n):
        size,flags,t,a,c,d,e,off=struct.unpack_from("<IIQQQQQQ",b,24+56*j)
        if flags or a or c or d or e or size>5*64*96*5 or t>=1000:
            raise ValueError("unsupported chunk")
        rows.append((t,off,size))
    return rows

def layout(root,part,ra,episode,t0=500):
    import re,struct
    f=Index(root,ra,part)
    h=f.page(0)
    ids=[m.start() for m in re.finditer(b"\x03\x02\x05",h)
          if h[m.start()+11:m.start()+31]==struct.pack("<5I",1,5,64,96,4)]
    n={"test":20,"train":50,"val":10}[part]
    if len(ids)!=n:
        raise ValueError("unrecognized episode headers")
    pos=struct.unpack_from("<Q",h,ids[episode]+3)[0]
    index=tree(h[pos:] if pos<len(h) else f.page(pos),1)
    frames=[0,*range(t0-40,t0+3)]
    pages=sorted({max((k,p) for k,p,_ in index if k<=t)[1] for t in frames})
    refs={k:(p,size)for off in pages for k,p,size in tree(f.page(off),0)}
    rows=[[t,*refs[t]] for t in frames]
    record=dict(url=f.url,ra=ra,episode=episode,split=part,total=f.size,chunks=rows)
    # The standard library trajectory-zero check guards against writer changes.
    fn=root/"meta"/part/str(ra)/(str(episode)+".json")
    if episode==0 and not fn.exists():
        locate(root,part,ra,episode,t0)
    write(fn,record)
    return record

def decode(b):
    import zlib
    d=zlib.decompressobj()
    raw=d.decompress(b,5*64*96*4+1)
    if not d.eof or d.unused_data or len(raw)!=5*64*96*4:
        raise ValueError("frame size")
    a=np.frombuffer(raw,"<f4").reshape(5,64,96)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite data")
    return a

def pack_frame(root,part,ra,idx,records):
    path=root/"frames"/part/str(ra)/f"{idx}.npz"
    if path.exists():
        return
    refs=[row["chunks"][idx] for row in records]
    t=refs[0][0]
    start=min(o for k,o,s in refs)
    end=max(o+s for k,o,s in refs)
    if end-start>8000000 or len(set(o for k,o,s in refs))!=len(refs):
        raise ValueError("unrecognized interleaving")
    url,sz=records[0]["url"],records[0]["total"]
    try:
        data=request(url,start,end-start,sz,tries=3)[0]
    except IOError:
        data=b"".join(request(url,i,min(524288,end-i),sz,tries=9)[0] for i in range(start,end,524288))
    out=[]
    for k,o,s in refs:
        if k!=t:raise ValueError("frame")
        a=decode(data[o-start:o-start+s])
        # Native data [z,x]. Transform to [row=x,column=z] everywhere.
        out.append(a[[2,0,1]].transpose(0,2,1))
    npfile(path,t=t,data=np.stack(out),sha=sha(data),start=start,size=end-start)

def main(root,part="test",workers=14):
    # The last writer batch in the published train files is used exclusively
    # as an additional holdout. Never fit or tune on these trajectories.
    episodes={"test":range(20),"val":range(10),"train":range(40,50),"dev":range(21,31),
              "extra":range(31,40)}[part]
    partition="train" if part in ("dev","extra") else part
    tasks=[(ra,e)for e in episodes for ra in RA]
    with ThreadPoolExecutor(workers)as pool:
        result={pool.submit(layout,root,partition,ra,i):(ra,i) for ra,i in tasks}
        records={}
        for i,f in enumerate(as_completed(result)):
            records[result[f]]=f.result()
            if (i+1)%7==0:print("metadata",part,i+1,len(tasks),flush=True)
        todo=[(ra,j)for j in range(44)for ra in RA]
        jobs={pool.submit(pack_frame,root,part,ra,j,[records[ra,e]for e in episodes]):(ra,j)
              for ra,j in todo}
        failures=[]
        for i,f in enumerate(as_completed(jobs)):
            try:f.result()
            except Exception as ex:
                print("retry later",jobs[f],type(ex).__name__,str(ex)[:95],flush=True)
                failures.append(jobs[f])
            if i%8==3:print("frames",part,i+1,len(todo),flush=True)
        if failures:raise ValueError(failures)
    print("RBC ready",part,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=14)
    parser.add_argument("--part",choices=["val","test","train","dev","extra"],default="test")
    opt=parser.parse_args()
    main(opt.root,opt.part,opt.workers)
