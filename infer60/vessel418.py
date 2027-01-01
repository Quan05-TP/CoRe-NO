"""Validated training prefix. Never parse a held-out measurement in this module."""
from pathlib import Path
import struct,zlib,io,sys,re,zipfile,hashlib,time
import numpy as np,scipy.io
from .registry import ar,save
from . import data407 as src
ROOT="vessel418a"
LIMIT=115*src.PART
def stream(home):
    root=home/src.ROOT
    z=root/"Vessel_Data.zip"
    if z.exists():
        assert src.digest(z,"md5")==src.TASK[1][-1]
        with zipfile.ZipFile(z)as f:
            for e in f.infolist():
                match=re.fullmatch("Vessel_Data/train/([0-9]+)[.]mat",e.filename)
                if not match:continue
                if e.header_offset+30+len(e.filename)+len(e.extra)+e.compress_size>LIMIT:continue
                assert e.file_size<14_000_000
                yield int(match[1]),f.read(e)
        return
    remain=b""
    for j in range(115):
        p=root/f"Vessel_Data_piece{j*src.PART}"
        chunk=p.read_bytes();assert len(chunk)==src.PART
        body=remain+chunk;start=0;remain=b""
        while start+30<=len(body):
            h=body[start:start+30]
            assert h[:4]==b"PK\x03\x04",start
            _,ver,flag,method,_,_,crc,n,m,n1,n2=struct.unpack("<4s5H3I2H",h)
            assert m<14_000_000 and n<=8_000_000 and n1<128 and n2<400
            assert flag&9==0
            e=start+30+n1+n2+n
            if e>len(body):break
            k=body[start+30:start+30+n1].decode("ascii")
            hit=re.fullmatch("Vessel_Data/train/([0-9]+)[.]mat",k)
            if hit:
                assert method==8
                d=zlib.decompressobj(-15)
                raw=d.decompress(body[e-n:e],m+1)
                assert d.eof and len(raw)==m and zlib.crc32(raw)==crc
                yield int(hit[1]),raw
            start=e
        remain=body[start:]
def read(raw,field=True):
    names=["sparse_sensor_data"]+(["p0"]if field else[])
    f=scipy.io.loadmat(io.BytesIO(raw),variable_names=names)
    y=f["sparse_sensor_data"].astype(np.float32)
    assert y.shape==(128,1800)and np.array_equal(np.where((y!=0).any(1))[0],np.arange(0,128,4))
    if field:
        x=f["p0"].astype(np.float32)
        assert x.shape==(128,128)and x.min()>=-.001 and x.max()<=1.001
        return y[::4],x
    return y[::4]
def prepare(home):
    r=home/ROOT
    r.mkdir(exist_ok=True)
    out={};seen={}
    for i,raw in stream(home):
        assert i not in out and 1<=i<=2800
        y,x=read(raw)
        out[i]=y,x
        seen[str(i)]=hashlib.sha256(raw).hexdigest()
        if len(out)%250==0:print("fields",len(out),i,flush=True)
    assert 1050<=len(out)<=1400
    print("total",len(out),flush=True)
    pieces={}
    for tag in ("train","val"):
        ids=sorted([i for i in out if (i%10>0)==(tag=="train")and i!=10])
        y,x=map(np.stack,zip(*[out[k]for k in ids]))
        path=r/(tag+".npz")
        h=save(path,wave=y,image=x,ids=np.array(ids))
        pieces[tag]=dict(n=len(ids),sha=h)
        print(tag,len(ids),np.round(np.quantile(np.std(y,axis=(1,2)),[0,.5,1]),5),
            np.round(np.quantile(np.std(x,axis=(1,2)),[0,.5,1]),5),flush=True)
    ar.put(r/"sealed.json",dict(chunks=115,members=seen,files=pieces))
    print("end",ar.stamp(r/"sealed.json"),flush=True)
if __name__=="__main__":prepare(Path(sys.argv[1]))
