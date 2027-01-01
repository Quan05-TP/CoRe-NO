"""H298. Stage the unstructured RIGNO release on the cluster only."""
from pathlib import Path
import sys,os,time,numpy as np,h5py
from concurrent.futures import ThreadPoolExecutor,as_completed
from .vault68 import read_part,digest
from .registry import ar
STAGE="mesh298a"
TASK={"Disk":("Wave-C-Sines.nc",2070439496,"a1f3cb629326b1cf02ee21d93a15f43a"),
      "Elbow":("Heat-L-Sines.nc",1770036424,"c8d4df85d4b6365bab6509064dff8453")}
PART=24*1024*1024


def download(home,k):
    root=home/STAGE
    root.mkdir(exist_ok=True)
    f,n,md=TASK[k]
    path=root/f
    u=["https://zenodo.org/records/15397980/files/"+f,
       "https://zenodo.org/api/records/15397980/files/"+f+"/content"]
    t=time.time()
    if not path.exists():
        def get(lo):
            hi=min(lo+PART,n)
            part=path.with_suffix(".piece"+str(lo))
            if not part.exists():ar.write(part,read_part(u,lo,hi,n))
            assert part.stat().st_size==hi-lo
            return part
        with ThreadPoolExecutor(4)as w:
            blocks=[w.submit(get,i)for i in range(0,n,PART)]
            for i,item in enumerate(as_completed(blocks),1):
                item.result()
                if i==1 or i%10==0:print(k,i,len(blocks),round(time.time()-t,1),flush=True)
        tmp=path.with_suffix(".building")
        with tmp.open("wb")as out:
            for item in blocks:out.write(item.result().read_bytes())
        assert digest(tmp,"md5")==md and tmp.stat().st_size==n
        os.replace(tmp,path)
        for item in blocks:item.result().unlink()
    assert digest(path,"md5")==md and path.stat().st_size==n
    h=ar.stamp(path)
    print(k,h,round(time.time()-t,2),flush=True)
    with h5py.File(path,"r")as a:
        desc={p:[list(q.shape),str(q.dtype)]for p,q in a.items()if isinstance(q,h5py.Dataset)}
        print("structure",desc)
        xy=a["x"][0,0].astype(float)
        print("range",xy.min(0),xy.max(0),xy.mean(0),len(np.unique(xy,axis=0)))
        print("sample positions",np.round(xy[:4],5))
    ar.put(root/(k+".json"),dict(source=f,size=n,md=md,sha=h,arrays=desc))
    print("end",k,flush=True)


if __name__=="__main__":download(Path(sys.argv[1]),list(TASK)[int(sys.argv[2])])
