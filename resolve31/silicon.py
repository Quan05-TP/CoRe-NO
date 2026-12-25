"""Held-out dispersive scalar wave recordings. Read one verified ZIP member by range."""
from pathlib import Path
import io,json,random,struct,sys,zipfile,zlib
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from inverse29.sampling import deposit,saved,uniform
from inverse29.periodic import pull
from observatory.h15.ranges import request,write,sha,put

REV="27b19aed0893b226038f73c1f2c6b87e0e933e53"
REPO="ZooBeasts/fdtd-2d-silicon-air-hole-scattering"
BASE="https://huggingface.co/datasets/"+REPO+"/resolve/"+REV+"/"
ORIGINS=(96,152,210)
STRIDES=(2,5)


def design():
    entries=list(range(1500))
    random.Random(42).shuffle(entries)
    return entries[:96]


def catalogue(root):
    import requests
    q=root/"fdtd.json"
    if not q.exists():
        meta={}
        for i in range(0,96,24):
            names=["FDTD/data/sample_%06d.npz"%j for j in design()[i:i+24]]
            r=requests.post("https://huggingface.co/api/datasets/"+REPO+"/paths-info/"+REV,
                data={"paths":names},timeout=50)
            r.raise_for_status()
            for v in r.json():
                assert v["path"] in names and v["size"]==v["lfs"]["size"]
                meta[v["path"]]={"size":v["size"],"oid":v["lfs"]["oid"]}
        assert len(meta)==96
        write(q,meta)
    return json.loads(q.read_bytes())


def member(data,offset,meta):
    name=meta.filename
    i=meta.header_offset-offset
    assert i>=0 and data[i:i+4]==b"PK\x03\x04" and meta.compress_type==8
    a,b=struct.unpack_from("<HH",data,i+26)
    assert data[i+30:i+30+a].decode()==name and 0<=b<128
    start=i+30+a+b
    raw=data[start:start+meta.compress_size]
    assert len(raw)==meta.compress_size and meta.file_size<=14400200
    decomp=zlib.decompressobj(-15)
    body=decomp.decompress(raw,meta.file_size+1)
    assert decomp.eof and not decomp.unused_data
    assert (zlib.crc32(body)==meta.CRC and len(body)==meta.file_size)
    return np.load(io.BytesIO(body),allow_pickle=False),sha(raw)


def sample(root,i,m):
    index=design()[i]
    key="Silicon%03d"%i
    dest=root/"records"
    if saved(dest,key):return
    file="FDTD/data/sample_%06d.npz"%index
    url=BASE+file
    total=m[file]["size"]
    tail_size=1<<16
    edge=pull(url,total-tail_size,tail_size,total)
    with zipfile.ZipFile(io.BytesIO(edge))as f:
        meta=f.getinfo("Ez.npy")
        off=total-tail_size+meta.header_offset
        table=[f.getinfo(k+".npy") for k in ("circles","layout_mode")]
    assert 0<off<total and 0<meta.compress_size<20000000
    head=pull(url,0,16384,total)
    circles,geometry=member(head,tail_size-total,table[0])
    mode=member(head,tail_size-total,table[1])[0].item()
    if circles.shape==(0,) and str(mode)=="calibration":
        # Calibration device without any circles. Hash the same
        # empty byte string for every replica of the empty layout.
        circles=circles.reshape(0,3)
    assert circles.ndim==2 and circles.shape[1]in (2,3) and np.isfinite(circles).all()
    geometry=sha(np.asarray(sorted(map(tuple,circles)),dtype="<f8").tobytes())
    blocks=[]
    length=meta.compress_size+256
    # Cache only verified progress on this member, never the 500 MB device file.
    for start in range(0,length,1<<22):
        n=min(1<<22,length-start)
        p=root/"fdtd"/key/f"{off+start}-{n}"
        if not p.exists():put(p,pull(url,off+start,n,total))
        raw=p.read_bytes()
        assert len(raw)==n
        blocks.append(raw)
    a,field=member(b"".join(blocks),meta.header_offset,meta)
    assert a.shape==(250,90,160) and a.dtype==np.float32 and np.isfinite(a).all()
    dates=np.array([c+s*np.arange(-4,3)for c in ORIGINS for s in STRIDES])
    ids=[f"Silicon-{index}-{c}-{s}"for c in ORIGINS for s in STRIDES]
    v=uniform(90)@a[dates]@uniform(160).T
    deposit(dest,key,v,ids,dates,url=url,oid=m[file]["oid"],file=index,
        archive=sha(edge),header=sha(head),offset=off,raw=field,geometry=geometry,
        mode=str(mode),clocks=dates.tolist())


def collect(root,workers):
    meta=catalogue(root)
    failed=[]
    with ThreadPoolExecutor(workers)as pool:
        fs={pool.submit(sample,root,i,meta):i for i in range(96)}
        for step,f in enumerate(as_completed(fs),1):
            try:
                f.result()
                if step%4==0:print("silicon",step,"of",96,flush=True)
            except Exception as e:
                print("failure",fs[f],repr(e)[:128],flush=True)
                failed.append(fs[f])
    if failed:raise ValueError(failed)


if __name__=="__main__":collect(Path(sys.argv[1]),int(sys.argv[2]))
