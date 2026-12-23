"""Curator only. Preserve sealed hashed ranges from the 3D thermal archive."""
from pathlib import Path
import sys,json,zlib,h5py,concurrent.futures as cf
import numpy as np
from ..h15 import rbc
from ..h15.ranges import request,read,sha,write,npfile
from ..h17.confined import LAGS

URL=rbc.REPO+"/3D/test/ra2500.h5"
TOTAL=32021158398
SHAPE=(6,32,48,48)
FRAMES=(*LAGS,-1,-2)
class Index(rbc.Index):
    def __init__(self,root):
        self.folder=root/"volume"/"index"
        self.url=URL
        self.size=TOTAL
        self.pos=0
        self.calls=0
        self.page(0)
def locate(root,episode,frames):
    f=Index(root)
    with h5py.File(f,"r")as h:
        d=h["states"+str(episode)]
        if (d.shape!=(1000,*SHAPE)or d.chunks!=(1,*SHAPE)or d.compression!="gzip"
                or d.dtype.str!="<f4"or d.shuffle or d.fletcher32):raise ValueError("field")
        rows=[]
        for t in frames:
            a=d.id.get_chunk_info_by_coord((t,0,0,0,0))
            if tuple(a.chunk_offset)!=(t,0,0,0,0)or a.filter_mask:raise ValueError("encoding")
            rows.append([int(episode),int(t),a.byte_offset,a.size])
        return rows

def decode(body):
    z=zlib.decompressobj()
    b=z.decompress(body,4*np.prod(SHAPE).item()+1)
    if not z.eof or z.unused_data or len(b)!=4*np.prod(SHAPE):raise ValueError("size")
    v=np.frombuffer(b,dtype="<f4").reshape(SHAPE)
    if not np.isfinite(v).all():raise ValueError("NaN")
    return v

def audit(root,episode):
    # Initial state only. No held response or interior history enters a model.
    n,t,off,size=locate(root,episode,[0])[0]
    body=request(URL,off,size,TOTAL)[0]
    q=decode(body)
    print(episode,sha(body),off,size,flush=True)
    print(np.column_stack((q.mean((1,2,3)),q.std((1,2,3)),q[:,0].mean((1,2)),
                           q[:,-1].mean((1,2)))),flush=True)


def sites():
    return [(x,j)for x in (0,24)for j in (6,18,30,42)]
CUT=500
def project(q):
    # [z,y,x] at fixed transverse locations. Two disjoint horizontal
    # half-domains preserve aspect pi. A probe never sees a second tile.
    from ..h16.dedalus import weights
    a,b=[weights((np.arange(k)+.5)/k)for k in (24,32)]
    x=np.stack([q[:,j,i:i+24].T for i,j in sites()])
    return (a@x@b.T).astype("f4")

def record(root,e):
    v=root/"volume"
    proof=v/"proof"/f"{e}.json"
    if proof.exists():return
    path=v/"positions"/f"{e}.json"
    if not path.exists():write(path,locate(root,e,[0,*[CUT-t for t in FRAMES]]))
    rows=json.loads(path.read_bytes())
    hashes=[];frames=[]
    for i,t,off,size in rows:
        if i!=e:raise ValueError("episode")
        key=v/"compressed"/f"{e}-{t}.npz"
        if not key.exists():
            blob=request(URL,off,size,TOTAL)[0]
            d=decode(blob)
            if t==0:
                s=d[0].mean((1,2))
                if not np.allclose(s,1.-(np.arange(32)+.5)/32.,atol=.012):
                    raise ValueError(("conductive start",i))
            # All temporal inputs/labels separated when rendering.
            npfile(key,x=project(d[0]),body=sha(blob),temp=sha(d[0].tobytes()))
        a=read(key)
        hashes.append([e,t,off,size,str(a["body"]),str(a["temp"])])
        if t:frames.append(a["x"])
    if [row[1]for row in hashes]!=[0,*[CUT-t for t in FRAMES]]:raise ValueError("missing times")
    x=np.stack(frames[:8],axis=1)
    x[:,:,5:15,5:15]=0.
    y=(frames[-1]-frames[-2])[:,8:12,8:12].reshape(len(sites()),16)
    src=v/"cache"/f"{e}.npz"
    dst=v/"reference"/f"{e}.npz"
    npfile(src,x=x,lag=LAGS)
    npfile(dst,y=y)
    write(proof,dict(episode=e,start=hashes[0][-1],frames=hashes,
                     input=sha(src.read_bytes()),response=sha(dst.read_bytes())))

def make(root,workers):
    Index(root)
    bad=[]
    with cf.ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(record,root,i):i for i in range(20)}
        for j,f in enumerate(cf.as_completed(jobs)):
            try:f.result()
            except Exception as exc:
                print("retry",jobs[f],str(exc)[:120],flush=True)
                bad.append(jobs[f])
            print("volume",j+1,"errors",len(bad),flush=True)
    if bad:raise ValueError(bad)
    rows=[json.loads((root/f"volume/proof/{e}.json").read_bytes())for e in range(20)]
    if len(set(q["start"]for q in rows))!=20:raise ValueError("repeated temperature")
    print("20 distinct thermal starts",flush=True)

if __name__=="__main__":
    if sys.argv[2]=="audit":audit(Path(sys.argv[1]),0)
    else:make(Path(sys.argv[1]),int(sys.argv[2]))
