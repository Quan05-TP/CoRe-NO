"""Read exactly six WaveBench inverse-source objects by ZIP ranges on the cluster."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,os,struct,sys,time,io,zipfile,zlib,requests,json
import numpy as np
from .vault68 import read_part
from .registry import ar,table
from .report69 import archive
STAGE="wave346a"
URL="https://zenodo.org/records/10629581/files/wavebench_dataset.zip"
ALT="https://zenodo.org/api/records/10629581/files/wavebench_dataset.zip/content"
MEDIA=("gaussian_lens","grf_isotropic","grf_anisotropic")
SOURCES=("thick_lines","mnist")
FILES=tuple(f"{s}_{m}"for s in SOURCES for m in MEDIA)
PART=24*1024*1024
LENGTH=(645549619,645986377,645766343,3425508,3451842,3451996)
OUT=(1376211712,1376211712,1367823104,16779616,16779616,16779616)

def index():
    with requests.get(URL,stream=True,timeout=(10,25),headers={"Range":"bytes=0-9","Accept-Encoding":"identity"})as r:
        assert r.status_code==206
        size=int(r.headers["Content-Range"].split("/")[-1])
        assert 147000000000<size<149000000000
    t=1048576
    tail=read_part([URL,ALT],size-t,size,size)
    z=zipfile.ZipFile(io.BytesIO(tail))
    assert len(z.namelist())==len(set(z.namelist()))
    rows=[]
    for j,key in enumerate(FILES):
        path=f"wavebench_dataset/time_varying/is/{key}.beton"
        f=z.getinfo(path)
        assert (f.file_size,f.compress_size,f.compress_type)==(OUT[j],LENGTH[j],8)
        external=f.header_offset+size-t
        assert 0<external<size-f.compress_size
        rows.append(dict(key=key,path=path,offset=external,crc=f.CRC,bytes=f.file_size,compressed=f.compress_size))
    return dict(length=size,directory=ar.sha(tail),objects=rows)

def extract(root,idx,task):
    key=task["key"]
    n=idx["length"];pos=task["offset"]
    urls=[URL,ALT]
    p=root/(key+".beton")
    meta=root/(key+".json")
    if p.exists()and meta.exists():
        assert ar.get(meta)["sha"]==ar.stamp(p)
        return
    header=read_part(urls,pos,pos+512,n)
    magic,_,flags,mode,*_,fn,ext=struct.unpack("<4s5H3I2H",header[:30])
    assert magic==b"PK\x03\x04"and mode==8 and not flags&1
    assert header[30:30+fn].decode()==task["path"]
    start=pos+30+fn+ext
    m=task["compressed"]
    def get(i):
        b=root/f"{key}.{i}.part"
        length=min(m-i,PART)
        if not b.exists():ar.write(b,read_part(urls,start+i,start+i+length,n))
        assert b.stat().st_size==length
        return b
    pieces=list(range(0,m,PART))
    with ThreadPoolExecutor(2)as pool:
        out=list(pool.map(get,pieces))
    print("fetched",key,m,flush=True)
    f0=p.with_suffix(".building")
    dec=zlib.decompressobj(-15)
    crc=0
    digest=hashlib.sha256()
    with f0.open("wb")as h:
        for f in out:
            data=dec.decompress(f.read_bytes(),task["bytes"]-h.tell()+1)
            assert not dec.unconsumed_tail and h.tell()+len(data)<=task["bytes"]
            crc=zlib.crc32(data,crc)
            digest.update(data)
            h.write(data)
    assert not dec.flush()and dec.eof and not dec.unused_data
    assert crc==task["crc"]and f0.stat().st_size==task["bytes"]
    sha=digest.hexdigest()
    if p.exists():assert ar.stamp(p)==sha
    else:os.replace(f0,p)
    ar.put(meta,dict(**task,sha=sha))
    for x in out:x.unlink()
    print("verified",key,sha,flush=True)


def info(f,n):
    # Named NDArray fields and 64-bit pointers following the public FFCV v2 layout.
    with f.open("rb")as h:
        version,nf,page,count,end=struct.unpack("<HHIQQ",h.read(24))
        assert version==2 and nf==2 and count==n
        for key in ("input","target"):
            x=h.read(1041)
            assert x[0]==4 and x[1:17].strip(b"\x00").decode()==key
            shapes=struct.unpack("<33Q",x[17:281])
            assert shapes[:3]==(1,128,128)and sum(shapes[3:-1])==0
            dtype=json.loads(x[281:281+shapes[-1]].decode())
            assert dtype[0][1]=="<f4"
        ptr=np.fromfile(h,dtype="<u8",count=n*2).reshape(n,2)
        assert (ptr>=h.tell()).all()and (ptr+65536<=end).all()and np.diff(np.sort(ptr.flatten())).min()>=65536
        h.seek(end)
        alloc=np.fromfile(h,dtype="<u8").reshape(-1,3)
        assert len(alloc)==2*n and np.all(alloc[:,2]==65536)
        assert np.array_equal(np.sort(alloc[:,1]),np.sort(ptr.flatten()))
        id_by_ptr=alloc[alloc[:,1].argsort(),0]
        assert np.array_equal(id_by_ptr,ptr.flatten().argsort()//2)
    return ptr

def fetch(root):
    tic=time.monotonic()
    p=root/"index.json"
    if not p.exists():ar.put(p,index())
    ix=ar.get(p)
    with ThreadPoolExecutor(3)as w:list(w.map(lambda x:extract(root,ix,x),ix["objects"]))
    rows=[]
    for j,item in enumerate(FILES):
        p=root/(item+".beton")
        row=ar.get(p.with_suffix(".json"))
        n=10000 if j<3 else 50
        ptr=info(p,n)
        assert ar.stamp(p)==row["sha"]
        rows.append(dict(**row,n=n,pointers=ar.sha(ptr.tobytes())))
    table(root/"files.csv",rows)
    ar.put(root/"sealed.json",dict(files=rows,length=ix["length"],tail=ix["directory"]))
    print("locked",ar.stamp(root/"sealed.json"),round(time.monotonic()-tic,1))
    archive(root.parent,root,["files.csv","index.json","sealed.json"],"pack346_")


if __name__=="__main__":
    p=Path(sys.argv[1])
    assert p.name==STAGE
    p.mkdir(exist_ok=True)
    fetch(p)
