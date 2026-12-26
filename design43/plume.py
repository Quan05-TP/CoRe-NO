"""Extract the two additional panels under THERMAL.md. Curator only."""
from pathlib import Path
import numpy as np
import zlib,zipfile,base64,time,os,json
from hashlib import sha256,md5
from . import archive as B

WIDTHS=(20,40,60)
GAPS=(1,2,4)
SPEED="89e5a267d5331a57f74ffbe1ae7ca63a"
PANELS=("RIHAC","Heated")
SIZE=(5184,4140)


def speed(folder):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"heated.zip"
    n=B.ITEMS[B.SPEED][1]
    if not path.is_file():
        start=time.time()
        f=folder/"heated.part"
        stride=2**24
        with f.open("wb")as sink:
            for p in range(0,n,stride):
                with B.io.BytesIO()as tmp:
                    B.download(B.SPEED,p,min(n,p+stride),tmp)
                    sink.write(tmp.getbuffer())
                print("speed",sink.tell(),n,round(time.time()-start,1),flush=True)
        assert f.stat().st_size==n
        check(f)
        os.replace(f,path)
    check(path)
    return path


def check(path):
    h=md5()
    with path.open("rb")as f:
        for x in iter(lambda:f.read(2**20),b""):h.update(x)
    assert h.hexdigest()==SPEED
    with zipfile.ZipFile(path)as z:
        entries=[[r.filename,r.file_size,r.compress_size,r.header_offset]for r in z.filelist]
        assert sha256(B.freeze(entries)).hexdigest()==B.ITEMS[B.SPEED][2]


def decode(raw):
    hdr,body=raw.split(b'<AppendedData encoding="base64">')
    assert b'WholeExtent="0 127 0 255 0 0"'in hdr and b'offset="0"'in hdr
    assert b'LittleEndian'in hdr and b'Float32'in hdr and b'vtkZLibDataCompressor'in hdr
    assert hdr.count(b'<DataArray')==1
    encoded=b''.join(body.split(b'</AppendedData>')[0].split())
    assert encoded.startswith(b'_')
    encoded=encoded[1:]
    n=int.from_bytes(base64.b64decode(encoded[:8])[:4],"little")
    assert 0<n<=16
    cut=4*((4*(3+n)+2)//3)
    h=np.frombuffer(base64.b64decode(encoded[:cut],validate=True),"<u4")
    count,size,last,*lens=map(int,h)
    assert count==n and len(lens)==n and (count-1)*size+(last or size)==128*256*4
    payload=base64.b64decode(encoded[cut:],validate=True)
    assert sum(lens)==len(payload)
    a=[]
    k=0
    for j,length in enumerate(lens):
        v=zlib.decompress(payload[k:k+length])
        assert len(v)==(last if j==count-1 and last else size)
        a.append(v)
        k+=length
    y=np.frombuffer(b"".join(a),"<f4").reshape(256,128)
    assert np.isfinite(y).all()
    return y


def read(z,j):
    start=f"heatedCylinder2d.cdb/{j:02}/"
    names=[start+f"{t*.05:.2f}.vti" for t in range(1,101)]
    candidates={r for r in z.namelist()if r.startswith(start) and r.endswith(".vti")}
    assert set(names)|{start+".vti",start+"0.00.vti"}==candidates
    out=[decode(z.read(name))for name in names]
    return np.stack(out),dict(names=names,crc=[z.getinfo(k).CRC for k in names])


def reduce(v,w):
    f=w//20
    assert v.shape==(7,w,w)and w%20==0
    return v.astype(np.float64).reshape(7,20,f,20,f).mean((2,4))


def cut(field,kind):
    nz,nx=field.shape[-2:]
    if kind==0:
        centers=[(nz//2,j*nx//8)for j in range(8)]
        starts=range(0,256,32)
    else:
        centers=[(128,64),(64,32),(64,96),(192,32),(192,96)]
        starts=range(0,100,25)
    for start in starts:
        for gap in GAPS:
            mat=field[start+gap*np.arange(7)]
            for w in WIDTHS:
                m=w//2
                for i,j in centers:
                    y=mat[:,i-m:i+m,(j+np.arange(-m,m))%nx]
                    if kind:assert 0<=j-m and j+m<=nx
                    yield (start,gap,w,i,j),reduce(y,w)


def store(folder,field,metadata,kind,j,xyz):
    code=f"{PANELS[kind]}_{j:02}"
    print("assemble",code,field.shape,flush=True)
    i,k,t=xyz.T
    rows=[]
    labels=[]
    for label,r in cut(field,kind):
        labels.append(label)
        rows.append(r[t+4,i,k])
    a=np.stack(rows)
    assert len(a)==(576,180)[kind] and a.shape[1]==387 and np.isfinite(a).all()
    h={}
    for key,col in (("report",a[:,:355]),("sealed",a[:,355:371]-a[:,371:])):
        p=folder/key/(code+".npy")
        p.parent.mkdir(exist_ok=True,parents=True)
        b=B.io.BytesIO()
        np.save(b,col.astype("<f4"),allow_pickle=False)
        raw=b.getvalue()
        if p.exists():assert p.read_bytes()==raw
        else:p.write_bytes(raw)
        h[key]=sha256(raw).hexdigest()
    (folder/"manifest").mkdir(exist_ok=True,parents=True)
    B.record(folder/"manifest"/(code+".json"),dict(source=metadata,labels=labels,**h))


def make(base,kind):
    from . import laboratory as L
    xyz=L.geometry(L.rolls.Layer(13000.,.005,"cpu")).numpy()
    folder=base/"buoyancy"
    if kind:
        path=speed(base/"gerris")
        with zipfile.ZipFile(path)as z:
            for j in range(1,24):
                y,m=read(z,j)
                store(folder,y,m,kind,j,xyz)
    else:
        for j in range(9):
            a,h,log=B.load(base/"rotation"/f"run{j}")
            store(folder,a,dict(header=h,data=log),kind,j,xyz)
