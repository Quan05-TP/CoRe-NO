"""Extract a pinned thermal archive with ten random-seed trajectories.

Read only a sequential prefix of the compressed archive. Use positive
allowlists for the one embedded dataset and archive member. No checkpoint
or serialized model from a third party is loaded.
"""
import tarfile,sys,json,time,io,hashlib,concurrent.futures
from pathlib import Path
import numpy as np
from . import outgroup
from ..h15.ranges import sha,write,npfile

REV="e8a9941a8287fb136501be704fbfd5d7d67a2318"
SRC="https://huggingface.co/datasets/chelseajohn/FNO-RBC2D_paper_artefacts/resolve/"+REV
FILE="fno_paper_data.tar.gz"
MEMBER="fno_paper_data/dedalus_data/dataset_256x64_Ra1e7_dt1e-2_update.h5"
TOTAL=16325246185
LENGTH=1048592768
OFFSET=16768
NSAMPLE=200
COUNT=10
SIZE=4*4*256*64
END=OFFSET+SIZE*NSAMPLE*COUNT
CUTS=tuple(12+15*i for i in range(13))
STEP=1<<24

def fetch(folder,start):
    import requests
    size=STEP
    path=folder/(str(start)+".gzpart")
    if not path.exists():
        for attempt in range(6):
            try:
                q="bytes=%d-%d"%(start,start+size-1)
                with requests.get(SRC+"/"+FILE,headers={"Range":q,"Accept-Encoding":"identity"},
                                  stream=True,timeout=(15,64))as v:
                    if (v.status_code!=206 or v.headers.get("Content-Range","")!=
                          "bytes %d-%d/%d"%(start,start+size-1,TOTAL)):raise ValueError("range")
                    stage=path.with_suffix(".part")
                    with stage.open("wb")as f:
                        for data in v.iter_content(65536):f.write(data)
                if stage.stat().st_size!=size:raise ValueError("length")
                stage.replace(path)
                break
            except Exception as exc:
                print("retry",start,attempt,type(exc).__name__,flush=True)
                if attempt==5:raise RuntimeError("failed at %d"%start)from None
                time.sleep(1.75*(attempt+1))
    if path.stat().st_size!=size:raise ValueError("size")
    return sha(path.read_bytes())

class Sequence:
    def __init__(self,folder,pins):
        self.folder,self.pins=folder,pins
        self.i=0
        self.buf=io.BytesIO()
    def read(self,n):
        out=b""
        while len(out)<n:
            q=self.buf.read(n-len(out))
            if q:out+=q
            elif self.i<len(self.pins):
                b=(self.folder/(str(STEP*self.i)+".gzpart")).read_bytes()
                if sha(b)!=self.pins[self.i]:raise ValueError("partial archive")
                self.buf=io.BytesIO(b)
                self.i+=1
            else:break
        return out

def collect(folder,n=3):
    folder.mkdir(parents=True,exist_ok=True)
    tic=time.monotonic()
    chunks=list(range(0,END+2*STEP,STEP))
    with concurrent.futures.ThreadPoolExecutor(n)as pool:
        hashes=[]
        for i,t in enumerate(pool.map(lambda j:fetch(folder,j),chunks)):
            hashes.append(t)
            print("fetched",i+1,len(chunks),round(time.monotonic()-tic,1),flush=True)
    prefix=folder/"fields.bin"
    if not prefix.exists():
        with tarfile.open(mode="r|gz",fileobj=Sequence(folder,hashes))as archive:
            for i,f in enumerate(archive):
                if i<2 and f.isdir():continue
                if f.name!=MEMBER or not f.isfile() or f.size!=LENGTH:raise ValueError("tar member")
                body=archive.extractfile(f)
                with (folder/"fields.tmp").open("wb")as stream:
                    for pos in range(0,END,1<<20):
                        chunk=body.read(min(1<<20,END-pos))
                        if not chunk:raise ValueError("prefix")
                        stream.write(chunk)
                    if stream.tell()!=END:raise ValueError("compressed length")
                (folder/"fields.tmp").replace(prefix)
                break
    if prefix.stat().st_size!=END:raise ValueError("truncated")
    h=hashlib.sha256()
    with prefix.open("rb")as f:
        while True:
            b=f.read(1<<20)
            if not b:break
            h.update(b)
    doc=dict(archive=FILE,member=MEMBER,retrieved=len(hashes)*STEP,length=TOTAL,revision=REV,
             consumed=END,block=STEP,compressed=hashes,inputs=h.hexdigest())
    write(folder/"prefix.json",doc)
    print("input",h.hexdigest(),round(time.monotonic()-tic,2),flush=True)

def inspect(folder):
    import h5py
    temp=folder/"header.h5"
    with (folder/"fields.bin").open("rb")as f:header=f.read(OFFSET)
    # Read only metadata from an explicitly bounded file. The output
    # half of each precomputed pair is unused.
    with temp.open("xb")as f:
        f.write(header)
        f.truncate(LENGTH)
    try:
        with h5py.File(temp,"r")as h:
            if set(h.keys())!={"inputs","outputs","infos"}:raise ValueError("keys")
            for k in h:
                if not isinstance(h.get(k,getlink=True),h5py.HardLink):raise ValueError("link")
            v=h["inputs"]
            if (v.shape!=(2000,4,256,64)or v.dtype.str!="<f4"or v.id.get_offset()!=OFFSET
                or v.chunks or v.compression or v.external):raise ValueError("inputs")
            m=h["infos"]
            for k,v in dict(dtData=.001,dtSample=.5,inStep=500,nSamples=200,
                              nSimu=10,iBeg=0,iEnd=100001,inSize=1,outStep=10).items():
                np.testing.assert_allclose(m[k][()],v,rtol=1.e-9)
            return [m[k][:]for k in ("xGrid","yGrid")]
    finally:temp.unlink()

if __name__=="__main__"and sys.argv[1]=="collect":
    root=Path(sys.argv[2])
    collect(root,*map(int,sys.argv[3:]))
    for x in inspect(root):
        print(x.shape,x.ravel()[:3],x.ravel()[-3:])


def perm():
    return np.random.default_rng(6125973).permutation(len(CUTS)*COUNT)

def field(folder):
    data=json.loads((folder/"prefix.json").read_bytes())
    if data['revision']!=REV or data['consumed']!=END:raise ValueError("record")
    x,y=inspect(folder)
    if x.shape!=(256,)or y.shape!=(64,):raise ValueError("coordinates")
    h=hashlib.sha256()
    with (folder/"fields.bin").open("rb")as f:
        while True:
            g=f.read(1<<20)
            if not g:break
            h.update(g)
    if h.hexdigest()!=data["inputs"]or data["inputs"]!="cf8bb934757569e5673851098a2bfd2c6fd99303f8fdda7b13659b993b331e83":
        raise ValueError("input")
    z=np.memmap(folder/"fields.bin",dtype="<f4",mode="r",offset=OFFSET,
                shape=(COUNT,NSAMPLE,4,256,64))
    return x,y,z,data["inputs"]

def conditions(folder):
    x,z,v,pin=field(folder)
    y=v[:,:,2]
    # Cadence and trajectory order sanity checks use only exterior readings,
    # away from plate boundary layers. Retain all runs for evaluation.
    a=y[:,:,24:48:4,16:48:4].astype(float).reshape(COUNT,NSAMPLE,-1)
    dist=lambda x:np.sqrt((x*x).mean(-1)).mean(1)
    near=dist(a[:,1:]-a[:,:-1])
    far=dist(a-np.roll(a,71,axis=1))
    cross=dist(a-np.roll(a,1,axis=0))
    lo=np.abs(y[:,:,:,0]-1.).max()
    hi=np.abs(y[:,:,:,-1]).max()
    print("exterior continuity ratios",np.round(near/far,4),np.round(near/cross,4),
          "plates",lo,hi,flush=True)
    if (not np.isfinite(near/far).all()or not np.isfinite(near/cross).all()or
        (near/far>.92).any()or (near/cross>.92).any()or max(lo,hi)>.15):
        raise ValueError("variable ordering")
    return x,z,y,pin

def release(folder,private,out):
    from ..h20 import stream
    from ..h19 import convection
    x,z,y,pin=conditions(folder)
    np.testing.assert_allclose(x-x[0],np.arange(256)/64.,atol=1.e-7)
    np.testing.assert_allclose(z,.5-.5*np.cos(np.pi*(np.arange(64)+.5)/64.),atol=1.e-7)
    # Periodic x in [0,4). Apply boundary exclusions before any aggregation.
    wx=outgroup.weights((x-x[0])/4.)
    wz=outgroup.weights(z)
    signatures=set()
    meta=[]
    rows=[]
    idx=np.asarray(CUTS)[:,None]+np.arange(-12,3)
    if len(np.unique(idx))!=idx.size or idx.min()<0 or idx.max()>=NSAMPLE:raise ValueError("indices")
    key="Turbulent"
    for i in range(COUNT):
        u=y[i]
        f=(wx@u@wz.T).astype("<f4")
        signature=sha(u[0].tobytes())
        if signature in signatures:raise ValueError("reused state")
        signatures.add(signature)
        convection.save(private,key,i,f[idx],cuts=CUTS,signature=signature,source_sha=pin)
        r=private/key
        p=json.loads((r/"proof"/f"{i}.json").read_bytes())
        a,b,t=np.transpose(stream.GRID)
        with np.load(r/"cache"/f"{i}.npz")as g:
            u=g["x"]
            if u[:,:,5:15,5:15].any():raise ValueError("interior")
            rows.append(u[:,12+t,a,b])
        meta.append(dict(key=key,index=i,n=len(idx),meta=p))
    obs=np.vstack(rows)[perm()]
    if len(np.unique(obs[:,:16],axis=0))!=len(obs)or np.ptp(obs[:,:16],axis=1).min()<=0:
        raise ValueError("pilot")
    path=private/"turbulent.json"
    write(path,dict(entries=meta))
    npfile(out/"thermal.npz",x=obs)
    proof=dict(cohort=sha(path.read_bytes()),n=len(obs),table=sha((out/"thermal.npz").read_bytes()))
    write(out/"thermal.json",proof)
    print(proof,len(signatures),sha((out/"thermal.json").read_bytes()),flush=True)

if __name__=="__main__"and sys.argv[1]=="release":
    release(*map(Path,sys.argv[2:]))
