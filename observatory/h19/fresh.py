"""Fresh start and archive audit for direct replication. No scorer here."""
import sys,itertools,json
from pathlib import Path
import numpy as np,h5py
from concurrent.futures import ThreadPoolExecutor,as_completed
from ..h18 import volume,pressure
from ..h15.ranges import request,read,write,sha,npfile
from ..h15 import rbc

V_URL=rbc.REPO+"/3D/val/ra2500.h5"
V_N=32019095843

class View(rbc.Index):
    def __init__(self,root):
        self.folder=root/"volume"/"index"
        self.url=V_URL
        self.size=V_N
        self.pos=0
        self.calls=0
        self.page(0)

def inspect(root):
    out=root/"volume"
    pos=out/"bins.json"
    if pos.exists():return json.loads(pos.read_bytes())
    chunks=[]
    with h5py.File(View(root),"r")as file:
        for e in range(20):
            x=file["states"+str(e)]
            if x.shape!=(1000,*volume.SHAPE)or x.chunks!=(1,*volume.SHAPE)or x.compression!="gzip":
                raise ValueError("bad 3D layout")
            if x.dtype.str!="<f4"or x.shuffle or x.fletcher32:raise ValueError("codecs")
            c=x.id.get_chunk_info_by_coord((0,0,0,0,0))
            if any(c.chunk_offset)or c.filter_mask:raise ValueError("start")
            chunks.append([e,c.byte_offset,c.size])
    write(pos,chunks)
    return chunks

def audit(root,old):
    chunks=inspect(root)
    def check(row):
        e,off,n=row
        p=root/"volume"/"fingerprints"/(str(e)+".json")
        if not p.exists():
            x=volume.decode(request(V_URL,off,n,V_N)[0])
            write(p,dict(episode=e,start=sha(x[0].tobytes())))
        return json.loads(p.read_bytes())["start"]
    with ThreadPoolExecutor(4)as pool:
        h=list(pool.map(check,chunks))
    oldset={json.loads((old/"volume"/"proof"/(str(i)+".json")).read_bytes())["start"] for i in range(20)}
    if len(oldset)!=20 or len(set(h))!=20:raise ValueError("3D repeats")
    print("val vs test",len(set(h)&oldset),"overlap",flush=True)
    write(root/"volume"/"starts.json",dict(validation=h,test=sorted(oldset),
         disjoint=sorted(set(h)-oldset),source=V_URL))

if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
