"""Read only uncompressed, pinned public ZIP members. Never read the velocity proxy into X.

Sampling is by condition *and* draw. No additional evaluation or normalization
arrays from either training or truth_bank are used. Only scalar entries 0:196
at predetermined frame indices are retained. All split checks are at group level.
"""
from pathlib import Path
import io,zipfile,itertools,json,time,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from ..h15.ranges import request,put,write,read,npfile,sha

PINS={
    "het-waves":("41d0bd5b1564ffea1296907cdf711aa31e0d6d23",(16,31,32,43,50,56,58,60,83,94)),
    "nonlinear-kg":("20d9ca5835dd7c2dfe9a2e4c7e80ed2f01e30d49",tuple(range(100,110))),
    "passive-scalar":("f263ab661eb1a5deb353091bf0e3a0fe9fdf5cc1",(0,7,17,19,45,54,71,78,85,94)),
    "euler":("45756f9bfb86c3d827356a7e60f98a776ae66126",(5,16,20,36,52,72,82,90,93,94)),
    "sqg":("c6668ce32e4076337c385098628f4da836f5f3a9",tuple(range(100,110)))
}
URL="https://huggingface.co/datasets/coarse-grained-forecasting-benchmark/"
A=48
B=256
CUT=196
FRAMES=(0,1,2,3,4,5,6,7,8,9,10,11,12,14,16,20,24,28,32,36,40)
LIMIT=2097152

def base(name):return URL+name+"/resolve/"+PINS[name][0]+"/"

def split(name):
    a=base(name)+"data/split.json"
    _,n=request(a,0,16)
    d=json.loads(request(a,0,n)[0])
    if tuple(d["test"])!=PINS[name][1]:raise ValueError("group identity")
    v=list(itertools.chain(*d.values()))
    if len(v)!=len(set(v)):raise ValueError("overlapping groups")
    return d

class Ranges:
    """Small header cache for archives up to 10 GB with stored numpy members."""
    def __init__(self,path):
        self.path=path
        self.head,self.n=request(path,0,2048)
        self.tail=request(path,self.n-4096,4096,self.n)[0]
        self.pos=0
    def tell(self):return self.pos
    def seek(self,n,ref=0):
        self.pos=[0,self.pos,self.n][ref]+n
        if self.pos<0:raise ValueError("negative seek")
        return self.pos
    def seekable(self):return True
    def read(self,n=-1):
        p=self.pos
        self.pos=min(self.n,p+n)if n>=0 else self.n
        if self.pos<=p:return b""
        if self.pos<=len(self.head):return self.head[p:self.pos]
        s=self.n-len(self.tail)
        if p>=s:return self.tail[p-s:self.pos-s]
        if self.pos-p>LIMIT:raise ValueError("unexpected extent")
        return request(self.path,p,self.pos-p,self.n)[0]


def header(name,test,index=0):
    domain="truth_bank/group_%04d.npz"%PINS[name][1][index] if test else "data/trajectories_fine.npz"
    path=base(name)+domain
    reader=Ranges(path)
    with zipfile.ZipFile(reader)as z:
        member="vecs.npy"if test else "vecs_train.npy"
        group="gid.npy"if test else "gids_train.npy"
        if z.getinfo(group).file_size>4096:raise ValueError("oversized id table")
        ids=[int(v)for v in np.load(io.BytesIO(z.read(group)),allow_pickle=False).reshape(-1)]
        info=z.getinfo(member)
        if info.compress_type or info.flag_bits:raise ValueError("need a plain offset")
        reader.seek(info.header_offset)
        head=reader.read(30)
        if head[:4]!=b"PK\x03\x04":raise ValueError("invalid member")
        start=reader.tell()+sum(int.from_bytes(head[t:t+2],"little") for t in (26,28))
        reader.seek(start)
        if np.lib.format.read_magic(reader)!=(1,0):raise ValueError("npy version")
        shape,order,dtype=np.lib.format.read_array_header_1_0(reader)
        offset=reader.tell()
        if order or dtype.str not in ("<f4","<f8"):raise ValueError("format")
        if offset+dtype.itemsize*int(np.prod(shape))!=start+info.file_size:raise ValueError("extent")
        if offset+int(np.prod(shape))*dtype.itemsize>reader.n:raise ValueError("extent")
    channels=392 if name in ("nonlinear-kg","het-waves")else 196
    sizes=(10000,41,channels)if test else (80,400 if name=="passive-scalar"else 200,41,channels)
    if sizes!=shape:raise ValueError((shape,sizes))
    if len(set(ids))!=len(ids)or len(ids)!=(1 if test else 80):raise ValueError("ids")
    if test and ids[0]!=PINS[name][1][index]:raise ValueError("test id")
    return dict(name=name,path=path,n=reader.n,ids=ids,offset=offset,shape=list(shape),dtype=dtype.str,
        test=test,group=group,member=member)

def inspect(name,test):
    d=split(name)
    if test:
        H=list(ThreadPoolExecutor(4).map(lambda i:header(name,True,i),range(10)))
    else:H=[header(name,False)]
    ids=[k for h in H for k in h["ids"]]
    if set(ids)-set(d["test"if test else "train"]):raise ValueError("manifest membership")
    return H


def chunk(h,index,count):
    d=np.dtype(h["dtype"])
    runs,t,w=h["shape"][-3:]
    extent=t*w*d.itemsize
    n=count*extent
    if count>runs or index>=len(h["ids"]):raise ValueError("batch outside group")
    start=h["offset"]+index*runs*extent
    parts=[]
    for p in range(0,n,LIMIT):
        parts.append(request(h["path"],start+p,min(n-p,LIMIT),h["n"])[0])
    raw=b"".join(parts)
    arr=np.frombuffer(raw,d).reshape(count,t,w)
    crop=arr[:,FRAMES,:CUT].astype("<f4")
    if not np.isfinite(crop).all():raise ValueError("non-finite input")
    return crop,sha(raw)

def one(root,h,i,count):
    gid=h["ids"][i]
    p=root/("%04d.npz"%gid)
    if not p.exists():
        v,key=chunk(h,i,count)
        npfile(p,v=v,key=np.array(key),gid=np.array(gid))
    doc=read(p)
    v=doc["v"]
    if not (v.shape==(count,len(FRAMES),CUT)and int(doc["gid"])==gid):raise ValueError("cache")
    return dict(gid=gid,chunk=str(doc["key"]),export=sha(p.read_bytes()),
                initial=sha(v[0,0].tobytes()),identical=bool(np.all(v[:,0]==v[:1,0])),
                difference=float(np.max(np.abs(v[:,0]-v[:1,0]))))

def stage(root,name,test,workers=5):
    p=root/name/("test"if test else "source")
    q=p/"layout.json"
    if q.exists():H=json.loads(q.read_bytes())
    else:
        H=inspect(name,test)
        write(q,H)
    if not all(h["path"].startswith(base(name))and h["test"]==test for h in H):raise ValueError(name)
    with ThreadPoolExecutor(workers)as pool:
        futures=[pool.submit(one,p,h,i,B if test else A)for h in H for i in range(len(h["ids"]))]
        items=[]
        for f in as_completed(futures):
            items.append(f.result())
            if len(items)%10==0:print(name,len(items),"of",len(futures),flush=True)
    items.sort(key=lambda x:x["gid"])
    write(p/"ranges.json",items)
    print(name,len(items),sum(t["identical"]for t in items),max(t["difference"]for t in items),flush=True)
    return items

if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]not in ("source","test"):raise ValueError("stage")
    for name in sys.argv[3:]or list(PINS):stage(root,name,sys.argv[2]=="test")
