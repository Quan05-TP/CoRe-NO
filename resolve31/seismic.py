"""Two fixed frequency bands from unseen train-split Devito wavefields, restricted HDF5 v1 reader."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import struct
import numpy as np
import h5py
from observatory.h15.ranges import sha, put, write, request
from inverse29.sampling import deposit, saved, uniform

REV = "c612dc2255f6dc4a139bb667f12eaaedf61a8d3d"
NAME = "subsurfacegen/field-scale-dataset"
BASE = "https://huggingface.co/datasets/"+NAME+"/resolve/"+REV+"/"
INDEX = "988fc0dfce5350cf31d1c9754ff69ba552fc16d4dd2407325dc0bf3844c46a64"
BANDS = ("3-6Hz","3-25Hz")
TIMES = tuple(range(51,70,3))


def catalogue(raw,previous):
    import requests
    import pyarrow.parquet as pq
    from inverse29.seismic import INDEX as PREVIOUS
    for f,path,digest in ((raw/"strain.parquet","data/train.parquet",INDEX),
                          (previous/"CoReNO-H29"/"sin.parquet","data/test_in_dist.parquet",PREVIOUS[0])):
        if not f.exists():
            res=requests.get(BASE+path,timeout=60)
            res.raise_for_status()
            put(f,res.content)
        assert sha(f.read_bytes())==digest
    parts = [v for v in pq.read_table(raw/"strain.parquet").to_pylist() if v["data_type"]=="wavefield" and v["frequency_band"] in BANDS]
    prev = [v for v in pq.read_table(previous/"CoReNO-H29"/"sin.parquet").to_pylist() if v["data_type"]=="wavefield"]
    prior=set(json.loads((previous/"CoReNO-H30"/"wave_index.json").read_bytes()))
    assert len(prior)==164
    prev.extend(v for v in pq.read_table(raw/"strain.parquet").to_pylist() if v["file_path"] in prior)
    assert len(set(v["slice_id"] for v in prev))==182
    models=sorted(set(r["model_id"]for r in parts))
    old=set(r["model_id"]for r in prev)
    def apart(r,t):
        return (r["model_id"]!=t["model_id"] or r["orientation"]!=t["orientation"]
                or abs(r["slice_index"]-t["slice_index"])>=60)
    rows=[]
    for model in models:
        chosen=[]
        for r in sorted(parts,key=lambda v:v["slice_id"]):
            if r["model_id"]==model and all(apart(r,t)for t in prev+chosen):
                chosen.append(r)
                if len(chosen)==2:break
        rows.extend(r for r in parts if r["slice_id"] in {t["slice_id"]for t in chosen})
        if len(chosen)<2: raise ValueError(("short",model,len(chosen)))
    assert len(models)==41 and set(models)==old and len(rows)==164
    assert len(set(r["slice_id"] for r in rows))==82
    assert not set(r["slice_id"] for r in rows).intersection(r["slice_id"] for r in prev)
    assert len(set(r["file_path"] for r in rows))==164 and all(r["split"]=="train" for r in rows)
    rows.sort(key=lambda r:(r["model_id"],r["slice_id"],r["frequency_band"]))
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


def build(root,workers,previous):
    import hdf5plugin
    assert h5py.h5z.filter_avail(32026)
    rows,table=catalogue(root,previous)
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
    build(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
