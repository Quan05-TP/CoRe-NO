"""Two fixed frequency bands from held-out Devito wavefields, restricted HDF5 v1 reader."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import struct
import numpy as np
import h5py
from observatory.h15.ranges import sha, put, write, request
from .sampling import deposit, saved, uniform

REV = "c612dc2255f6dc4a139bb667f12eaaedf61a8d3d"
NAME = "subsurfacegen/field-scale-dataset"
BASE = "https://huggingface.co/datasets/"+NAME+"/resolve/"+REV+"/"
INDEX = ("304b9b20d96d9ec4370caf548749a5e80bac0b3d0e10f218a5ee4aba5ffd8bff",
         "0a92ee9eb7276cdf070890471a799c10de63e8c41090d609bc1ae39f5d125c36")
BANDS = ("3-6Hz","3-12Hz")
TIMES = tuple(range(54,73,3))


def catalogue(raw):
    import requests
    import pyarrow.parquet as pq
    rows = []
    for i,k in enumerate(("in","out")):
        f = raw/("s"+k+".parquet")
        if not f.exists():
            res = requests.get(BASE+f"data/test_{k}_dist.parquet", timeout=60)
            res.raise_for_status()
            put(f,res.content)
        assert sha(f.read_bytes())==INDEX[i]
        s = [v for v in pq.read_table(f).to_pylist()
             if v["data_type"]=="wavefield" and v["frequency_band"] in BANDS]
        assert len(s)==(200,160)[i]
        assert all(v["split"]==f"test_{k}_dist" for v in s)
        rows.extend(sorted(s,key=lambda v:(v["slice_id"],v["frequency_band"])))
    assert len(set(v["slice_id"] for v in rows))==180
    assert len(set(v["file_path"] for v in rows))==360
    f = raw/"wave_index.json"
    if not f.exists():
        table={}
        for j in range(0,len(rows),40):
            paths=[v["file_path"] for v in rows[j:j+40]]
            res=requests.post("https://huggingface.co/api/datasets/"+NAME+"/paths-info/"+REV,
                              data={"paths":paths},timeout=50)
            res.raise_for_status()
            for v in res.json():
                assert v["path"] in paths and v["size"]==v["lfs"]["size"]
                table[v["path"]]={"size":v["size"],"oid":v["lfs"]["oid"]}
        assert len(table)==len(rows)
        write(f,table)
    return rows,json.loads(f.read_bytes())


def lookup(url,total,x0,cache):
    # A lookup needs only three HDF5 index pages, plus a second
    # leaf when the seven consecutive times cross a boundary.
    class Cached:
        def __init__(self):
            self.buf={}
        def page(self,p):
            if p not in self.buf:
                f=cache/str(p)
                n=min(total-p,131072 if p==0 else 16384)
                if not f.exists():
                    put(f,request(url,p,n,total,tries=4)[0])
                b=f.read_bytes()
                assert len(b)==n
                self.buf[p]=b
            return self.buf[p]
    index=Cached()
    import io
    class Metadata(io.RawIOBase):
        def __init__(self):
            self.p=0
        def seek(self,off,whence=0):
            self.p=off+(0,self.p,total)[whence]
            return self.p
        def tell(self):return self.p
        def readinto(self,dst):
            n=len(dst)
            p=self.p
            assert p+n<=total
            if p+n<=131072:
                dst[:]=index.page(0)[p:p+n]
            else:
                assert n<=16384,(p,n)
                dst[:]=index.page(p)[:n]
            self.p+=n
            return n
    index.page(0)
    with h5py.File(Metadata(),"r") as h:
        d=h["wavefield"]
        assert d.shape==(358,1000,619) and d.chunks==(1,256,256) and d.dtype.str=="<f4"
        pl=d.id.get_create_plist()
        assert pl.get_nfilters()==1
        assert pl.get_filter(0)[:3]==(32026,1,(1,0,4,262144,3,1,5,3,1,256,256))
    page=index.page(0)
    start=page.index(b"TREE\x01\x02")
    def retrieve(t):
        key=(t,x0,0,0)
        p=start
        for level in (2,1,0):
            b=page[p:] if p<131072 else index.page(p)
            if b[:6]!=b"TREE\x01"+bytes([level]):
                raise ValueError(("index depth",p,level))
            n=struct.unpack_from("<H",b,6)[0]
            assert 1<=n<=64
            leaf=[struct.unpack_from("<II5Q",b,24+48*j) for j in range(n)]
            children=[v for v in leaf if v[2:6]<=key]
            length,mask,*entry,off=children[-1]
            if not level:
                assert tuple(entry)==key and not mask and 0<length<350000 and off+length<=total
                return off,length
            p=off
    return [retrieve(t) for t in TIMES]


def extract(work):
    root,i,r,m=work
    key=f"Devito{i:03}"
    rec=root/"records"
    if saved(rec,key):
        return key
    import hdf5plugin
    url=BASE+r["file_path"]
    total=m["size"]
    src=int(round(100*r["source_x_km"]))
    x0=256*(src//256)
    left=src-x0
    addr=lookup(url,total,x0,root/"devito"/key)
    chunks=[request(url,p,n,total,tries=5)[0] for p,n in addr]
    with h5py.File(key,"w",driver="core",backing_store=False) as h:
        d=h.create_dataset("data",shape=(7,256,256),chunks=(1,256,256),dtype="<f4",
                           **hdf5plugin.Blosc2(cname="zstd",clevel=3,filters=1))
        for j,b in enumerate(chunks):
            d.id.write_direct_chunk((j,0,0),b)
        a=d[()]
    assert np.isfinite(a).all()
    views=[]
    bounds=[]
    for width in (120,200):
        x=max(0,min(left-width//2,min(256,1000-x0)-width))
        z=144-width//2
        q=uniform(width)
        views.append(q@a[:,x:x+width,z:z+width]@q.T)
        bounds.append([x+x0,z,width])
    deposit(rec,key,views,[key+"x120",key+"x200"],np.tile(.014*np.array(TIMES),(2,1)),
            raw=[sha(b)for b in chunks],url=url,index=addr,oid=m["oid"],
            split=r["split"],model=r["model_id"],slice=r["slice_id"],band=r["frequency_band"],
            t=TIMES,output=bounds,source_column=src)
    return key


def build(root,workers):
    import hdf5plugin
    assert h5py.h5z.filter_avail(32026)
    rows,table=catalogue(root)
    jobs=[(root,i,r,table[r["file_path"]]) for i,r in enumerate(rows)]
    # Keep h5py file-object callbacks out of any other thread holding
    # the global HDF5 lock. Otherwise file finalization can deadlock.
    errors=[]
    with ProcessPoolExecutor(workers) as pool:
        pending={pool.submit(extract,b):b[1]for b in jobs}
        for step,task in enumerate(as_completed(pending),1):
            try:
                task.result()
                if step%8==0:print("stored",step,"of",len(jobs),flush=True)
            except Exception as e:
                errors.append(pending[task])
                print("failure",pending[task],repr(e)[:135],flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__=="__main__":
    build(Path(sys.argv[1]),int(sys.argv[2]))
