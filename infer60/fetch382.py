"""Fetch two pinned OpenQPAIData archives on GPFS. Inspect HDF5 metadata only."""
from pathlib import Path
import sys,time,zipfile,io,os,json
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,h5py
from .vault68 import read_part,digest
from .registry import ar
ROOT="fetch382a"
PART=16*1024*1024
TASK=(("invision",238064334,"a3ab81d0256feb2ffa8412b3ed40efa6"),("tropus",286740645,"e826db69f96eeeadb7e18a459114b9e9"))
def fetch(root,i):
    tag,n,md=TASK[i]
    name=tag+".zip"
    path=root/name
    urls=[f"https://zenodo.org/records/14044853/files/{name}",f"https://zenodo.org/api/records/14044853/files/{name}/content"]
    if not path.exists():
        def get(lo):
            hi=min(n,lo+PART)
            p=root/f"{tag}_piece{lo}"
            if not p.exists():ar.write(p,read_part(urls,lo,hi,n))
            assert p.stat().st_size==hi-lo
            return p
        with ThreadPoolExecutor(3)as pool:
            jobs=[pool.submit(get,k)for k in range(0,n,PART)]
            for j,f in enumerate(as_completed(jobs)):
                f.result()
                if j%4==0:print("piece",i,j,len(jobs),flush=True)
        tmp=path.with_suffix(".building")
        with tmp.open("xb")as f:
            for item in jobs:f.write(item.result().read_bytes())
        assert digest(tmp,"md5")==md and tmp.stat().st_size==n
        os.replace(tmp,path)
        for item in jobs:item.result().unlink()
    assert digest(path,"md5")==md and path.stat().st_size==n
    schema={}
    with zipfile.ZipFile(path)as z:
        assert sum(v.file_size for v in z.infolist())<4_000_000_000
        names=[p for p in z.namelist()if p.lower().endswith((".hdf5",".h5",".ipasc"))and "__MACOSX"not in p]
        print(tag,"H5 count",len(names),names[:2],names[-2:],flush=True)
        if not names:
            print(z.namelist()[:8])
            print([k for k in z.namelist()if "raw"in k][:5])
        assert names
        with h5py.File(io.BytesIO(z.read(sorted(names)[0])),"r")as f:
            def inspect(p,v):
                if isinstance(v,h5py.Dataset):
                    if len(schema)<42 or np.prod(v.shape)>10000:
                        schema[p]=[list(v.shape),str(v.dtype)]
            f.visititems(inspect)
            print("keys",list(f),schema,flush=True)
        log=dict(files=sorted(names),schema=schema,name=name,size=n,md=md,sha=ar.stamp(path))
        ar.put(root/f"part{i}.json",log)
    print("end",i,ar.stamp(root/f"part{i}.json"),flush=True)
if __name__=="__main__":
    root=Path(sys.argv[1])/ROOT
    root.mkdir(exist_ok=True)
    fetch(root,int(sys.argv[2]))
