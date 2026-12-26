"""Read consecutive snapshot IDs of the reserved porous convection series."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import io,zipfile
import numpy as np
from scipy.io import loadmat
from design43 import archive as B,records as R,isolate as I
from . import isobel as Z

ID="17529345"
N=10253848073
PIN="6c6a2896272defb70ed7e28490b400754974523dcec00a401413de5c08c41f0e"
B.ITEMS[ID]=("SIMULATIONS_C.zip",N,None)
PLANES=("center","boundary")
RUNS=tuple(range(1,12))+(14,)
WIDTHS=(20,40,60,80)


def inventory(base):
    # The header check in design43.archive pre-dates the CRC and type
    # fields in our pin. Confirm the full directory here.
    path=base/"directory.bin"
    start=10253802235
    if not path.exists():
        buf=io.BytesIO()
        B.download(ID,start,N,buf)
        R.put(path,buf.getvalue())
    data=path.read_bytes()
    assert len(data)==N-start

    class Directory(io.RawIOBase):
        pos=0
        def read(self,size=-1):
            assert self.pos>=start
            if size<0:size=N-self.pos
            blob=data[self.pos-start:self.pos-start+size]
            self.pos+=len(blob)
            return blob
        def seek(self,at,whence=0):
            self.pos=at+(0,self.pos,N)[whence]
            return self.pos
        def tell(self):return self.pos

    with zipfile.ZipFile(Directory())as z:files=z.filelist
    rows=[[r.filename,r.file_size,r.compress_size,r.header_offset,r.CRC,r.compress_type] for r in files]
    assert len(rows)==417 and R.pin(rows)==PIN
    keys={f"SIMULATIONS_C/C{i}/T_{p}_{j}.mat":(i,h,j) for i in range(1,19)
          for h,p in enumerate(PLANES) for j in range(1,11)}
    src={keys[r.filename]:r for r in files if r.filename in keys}
    assert len(src)==360
    chosen=tuple(i for i in range(1,19) if max(r.file_size for (s,_,_),r in src.items() if i==s)<5000000)
    assert chosen==RUNS
    return {k:r for k,r in src.items() if k[0] in chosen}


def digest(f):
    t=loadmat(io.BytesIO(f.read()),variable_names=["Tred"])["Tred"]
    assert t.dtype==np.float64 and t.ndim==2 and np.isfinite(t).all()
    n,w=t.shape
    assert w==n and n in (384,512,768)
    # Retain enough for the same grids and all clocks. Do not retain
    # a full simulation snapshot locally.
    x=t+.5
    crops=[]
    for width in WIDTHS:
        step=width//20
        for a in (1,3,5,7):
            for b in (1,3,5,7):
                u,v=a*n//8-width//2,b*n//8-width//2
                tile=x[u:u+width,v:v+width]
                crops.append(tile.reshape(20,step,20,step).mean((1,3)))
    return np.asarray(crops),n


def code(k):return "C%02d_%d_%02d"%k


def acquire(base,k,r):
    stem=base/code(k)
    stamp=stem.with_suffix(".json")
    file=stem.with_suffix(".npy")
    if not stamp.is_file():
        (v,n),proof=B.unpack(base,ID,r,digest)
        R.put(file,I.array(v))
        metadata=dict(proof,width=n,file=R.checksum(file),member=k)
        R.put(stamp,R.encode(metadata))
    m=R.read(stamp)
    assert m["crc"]==r.CRC and m["name"]==r.filename and m["member"]==list(k)
    assert R.checksum(file)==m["file"]
    return m


def collect(root,workers=2):
    base=root/"porous"
    base.mkdir(exist_ok=True,parents=True)
    src=inventory(base)
    order=sorted(src,key=lambda q:src[q].file_size)
    assert len(src)==len(RUNS)*2*10
    pieces={}
    with ThreadPoolExecutor(workers)as pool:
        tasks={pool.submit(acquire,base,k,src[k]):k for k in order}
        for i,item in enumerate(as_completed(tasks),1):
            pieces[code(tasks[item])]=item.result()
            if i%10==0:print("mat",i,flush=True)
    q,_,_=Z.geometry()
    x,z,t=q.T
    out=[]
    truth=[]
    meta=[]
    for plane in range(2):
        for run in RUNS:
            assert len({pieces[code((run,plane,j))]["width"]for j in range(1,11)})==1
            data=np.stack([np.load(base/(code((run,plane,j))+".npy"),allow_pickle=False)
                           for j in range(1,11)])
            assert data.shape==(10,64,20,20)
            for start in range(4):
                out.append(data[start+4+t,:,x,z].T)
                h=data[start+6,:,8:12,8:12]-data[start+5,:,8:12,8:12]
                truth.append(h.reshape(-1,16))
                meta.extend((plane,run,start,width,k)for width in WIDTHS for k in range(16))
    result=dict(directory=PIN,pieces=pieces)
    for k,data,cols in [("report",np.concatenate(out),83),("sealed",np.concatenate(truth),16),
                         ("groups",np.asarray(meta),5)]:
        assert data.shape==(6144,cols)and np.isfinite(data).all(),(k,data.shape)
        path=base/(k+".npy")
        R.put(path,I.array(data.astype("<i4"if k=="groups"else "<f4")))
        result[k]=R.checksum(path)
    R.put(base/"manifest.json",R.encode(result))
    print("porous complete",R.pin(result),flush=True)
    return result
