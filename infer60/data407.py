"""Two independent datasets on GPFS. Only examine metadata of training arrays."""
from pathlib import Path
import sys,time,zipfile,io,os,json
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,h5py
from .vault68 import read_part,digest
from .registry import ar
ROOT="data407a"
PART=32*1024*1024
TASK=(("dataset",2850571643,"52f56c981e653658925e5922126022ce"),("Vessel_Data",7723836322,"7819e0c516946e7666abca484ca21501"))
def fetch(root,i):
    tag,n,md=TASK[i]
    name=tag+".zip"
    path=root/name
    rec=(13870914,10719987)[i]
    urls=[f"https://zenodo.org/records/{rec}/files/{name}",f"https://zenodo.org/api/records/{rec}/files/{name}/content"]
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
                if j%8==0:print("piece",i,j,len(jobs),flush=True)
        tmp=path.with_suffix(".building")
        if tmp.exists() and tmp.stat().st_size==n and digest(tmp,"md5")==md:os.replace(tmp,path)
        if not path.exists():
            with tmp.open("xb")as f:
                for item in jobs:f.write(item.result().read_bytes())
            assert digest(tmp,"md5")==md and tmp.stat().st_size==n
            os.replace(tmp,path)
        for item in jobs:item.result().unlink()
    assert digest(path,"md5")==md and path.stat().st_size==n
    import scipy.io as sio
    with zipfile.ZipFile(path)as z:
        info=z.infolist()
        total=sum(x.file_size for x in info)
        assert total<150_000_000_000
        print(tag,len(info),total,flush=True)
        out={}
        if i==0:
            for m in info:
                f=m.filename
                if not f.startswith("dataset/"):continue
                if 'prepro/train/'in f and f.endswith(".npy") and not Path(f).name.startswith("._"):
                    with z.open(m)as src:
                        version=np.lib.format.read_magic(src)
                        shape,order,dt=np.lib.format._read_array_header(src,version)
                        out[f]=[list(shape),order,str(dt),m.file_size]
                if f=="dataset/dataset_info.json" and m.file_size<200000:
                    obj=json.loads(z.read(f))
                    if isinstance(obj,dict):print(f,str(list(obj))[:500],flush=True)
        else:
            assert "Vessel_Data/train/1.mat"in z.namelist()
            assert z.getinfo("Vessel_Data/train/1.mat").file_size<16_000_000
            buf=io.BytesIO(z.read("Vessel_Data/train/1.mat"))
            if buf.read(10)==b"MATLAB 7.3":
                buf.seek(0)
                with h5py.File(buf,"r")as a:
                    for key in a:
                        if isinstance(a[key],h5py.Dataset):out[key]=[list(a[key].shape),str(a[key].dtype)]
            else:
                buf.seek(0)
                out["fields"]=sio.whosmat(buf)
        print(out,flush=True)
        log=dict(schema=out,name=name,size=n,md=md,sha=digest(path))
        flag=root/f"part{i}.json"
        if not flag.exists():ar.put(flag,log)
        assert json.loads(json.dumps(log))==ar.get(flag)
    print("end",i,ar.stamp(flag),flush=True)
if __name__=="__main__":
    root=Path(sys.argv[1])/ROOT
    root.mkdir(exist_ok=True)
    fetch(root,int(sys.argv[2]))
