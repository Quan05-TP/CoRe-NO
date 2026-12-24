"""Curate two external data producers. No interpolation or training."""
from pathlib import Path
import hashlib,io,sys,struct,zipfile,zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.io import loadmat
from horizon27.sampling import deposit,saved,uniform
from horizon27.transfer import get
from observatory.h15.ranges import sha

RAY = ("1p1e5","1p6e4","2e4","2p5e5","5p1e5")
SIZE = (941248442,932502243,933848207,943192718,1678505485)
TEST = "https://zenodo.org/api/records/15832023/files/RBC_data_test.mat/content"
BASE = "https://zenodo.org/api/records/22695255/files/ConvExt_Valori_2021_Ra_{}_Pr_0p7.zip/content"


def nodes(n):
    k=np.minimum(np.floor(np.linspace(0.,20.,n)).astype(int),19)
    b=np.eye(20)[k].T
    return b/b.sum(1,keepdims=True)


def state(root,src):
    f=src/"15832022_RBC_data_test.mat"
    if not f.exists():
        import requests
        answer=requests.get(TEST,timeout=90)
        answer.raise_for_status()
        raw=answer.content
    else:
        raw=f.read_bytes()
    assert len(raw)==6043309 and hashlib.md5(raw).hexdigest()=="d7662f77afc5fd6c37bda94047eb7208"
    a=loadmat(io.BytesIO(raw),variable_names=["X_te","time_te"])
    assert np.array_equal(a["time_te"][0],np.arange(201)*.5)
    assert a["X_te"].shape==(4257,201)
    data=a["X_te"].T.reshape(201,129,33)
    v=nodes(129)@data@nodes(33).T
    t=np.arange(196).reshape(28,7)
    deposit(root,"DEIM",v[t],[f"DEIM-{j:03}" for j in t[:,0]],t*.5,
            sha=sha(raw),url=TEST)
    print("DEIM",t.shape,flush=True)


def block(bb,info):
    assert bb[:4]==b"PK\x03\x04"
    name,extra=struct.unpack_from("<HH",bb,26)
    assert bb[30:30+name].decode()==info.filename and info.compress_type==8
    length=30+name+extra+info.compress_size
    raw=zlib.decompress(bb[30+name+extra:length],-15)
    assert len(raw)==info.file_size and zlib.crc32(raw)==info.CRC
    return raw


def velocity(key,raw):
    x,y=(112,91) if key=="5p1e5" else (84,68)
    # Numeric column five is the out-of-plane velocity W.
    rows=np.loadtxt(io.BytesIO(raw),skiprows=4,usecols=(0,1,4,6))
    if rows.shape!=(x*y,4) or not np.isfinite(rows).all():
        raise ValueError(("measurement",key,rows.shape))
    frame=rows.T.reshape(4,y,x).transpose(0,2,1)
    frame=frame[:,:106,:88] if x==112 else frame[:,1:79,:66]
    a,b,w,valid=frame
    assert np.isin(valid,[0,1]).all()
    stamp=float(raw.splitlines()[3].split(b'SOLUTIONTIME=')[1])
    assert np.all(np.diff(a[:,0])) and np.all(np.diff(b[0]))
    q=uniform(a.shape[0])@w@uniform(a.shape[1]).T
    return q,sha(np.ascontiguousarray(frame[:2]).tobytes()),int(np.sum(valid==0)),stamp


def starts(root,parts,key):
    n=SIZE[RAY.index(key)]
    url=BASE.format(key)
    begin=n-1950000
    tail=get(parts,url,n,begin,n-begin)
    z=zipfile.ZipFile(io.BytesIO(tail))
    assert len(z.infolist())==10000
    meta=sha(tail)
    for i in range(1,10000,156):
        if i>1+156*63:
            break
        name=f"PIV{key}_{i:05}"
        fs=[z.getinfo(f"Ra_{key}_Pr_0p7/B{j:05}.dat") for j in range(i,i+7)]
        yield root,parts,key,n,url,begin,name,i,fs,meta


def window(row):
    root,parts,key,n,url,begin,name,i,fs,meta=row
    if saved(root,name):
        return name
    start=fs[0].header_offset+begin
    length=fs[-1].header_offset+begin-start+fs[-1].compress_size+512
    data=get(parts,url,n,start,length,workers=1)
    values=[]
    coords=[]
    invalid=[]
    stamps=[]
    for f in fs:
        offset=f.header_offset+begin-start
        assert 0<=offset<len(data)
        w,grid,missing,stamp=velocity(key,block(data[offset:],f))
        values.append(w)
        coords.append(grid)
        invalid.append(missing)
        stamps.append(stamp)
    time=np.asarray(stamps)[None]
    assert len(set(coords))==1
    deposit(root,name,np.stack(values)[None],[name],time,
            url=url,sha=sha(data),first_index=i,coordinate=coords[0],invalid=invalid,
            offset=start,nbytes=length,central=meta)
    return name


if __name__=="__main__":
    out,src=map(Path,sys.argv[1:3])
    if not saved(out,"DEIM"):
        state(out,src)
    for k in RAY:
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs=list(starts(out,src/"parts",k))
            assert len(jobs)==64
            for i,x in enumerate(pool.map(window,jobs),1):
                if i%16==0:
                    print(k,x,i,flush=True)
