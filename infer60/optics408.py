"""Stage the published train and validation splits on GPFS. Do not read test arrays."""
from pathlib import Path
import sys,math,os,shutil,time,zipfile,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .registry import ar
from .data407 import ROOT as SOURCES,TASK
ROOT="optics408a"
BASE="dataset/simulated_scans/prepro/"
def setup(home):
    p=home/SOURCES/"part0.json"
    for _ in range(1800):
        if p.exists():break
        time.sleep(3.)
    src=ar.get(p)
    f=p.parent/"dataset.zip"
    assert src["size"]==TASK[0][1]and src["md"]==TASK[0][2]and src["name"]==f.name
    assert ar.stamp(f)==src["sha"]
    return f
def read(z,root,path):
    f=root/path.replace("/",".")
    with zipfile.ZipFile(z)as src:
        m=src.getinfo(BASE+path+".npy")
        assert m.file_size<=7_000_000_000
        if not f.exists():
            t=f.with_name(f.name+".pending")
            with src.open(m)as u,t.open("xb")as v:shutil.copyfileobj(u,v,4*1024**2)
            os.replace(t,f)
        assert f.stat().st_size==m.file_size
    y=np.load(f,allow_pickle=False,mmap_mode="r")
    assert y.dtype.kind in "fbiu"
    print("data",path,y.shape,y.dtype,y.flags.c_contiguous,flush=True)
    return dict(file=f.name,shape=list(y.shape),dtype=str(y.dtype),sha=ar.stamp(f))
def inspect(root,key,rec):
    def val(k):
        f=root/rec[key+"/"+k]["file"]
        return np.load(f,allow_pickle=False,mmap_mode="r")
    def fields(t):return np.concatenate([np.min(t,0),np.mean(t,0),np.std(t,0),np.max(t,0)])
    x,p,y,w=[val(k)for k in "XPYW"]
    n=len(x)
    print("format",key,x.shape,p.shape,y.shape,w.shape,flush=True)
    for tag,d in (("X",x),("P",p),("Y",y),("W",w)):
        t=d[:240].astype(float)
        print(tag,np.round(fields(t.reshape(-1,t.shape[-1])),5)[:26],flush=True)
    if key=="val":
        j=val("m")
        print("mask",j.shape,j.dtype,np.unique(j[:512])[:15])
        mask=np.asarray(j).reshape(n,-1)
        print("rows",np.quantile(mask.sum(1),[0,.05,.5,.95,1]))
        if mask.shape[1]==x.shape[1]:
            for val0 in (0,1):
                ok=mask[:100]==val0
                print("observability",val0,np.std(x[:100][ok]),np.std(p[:100][ok]),np.mean(np.abs(x[:100][ok])<1.e-8))
    else:
        for j in range(p.shape[-1]):
            print("pos",j,np.round(np.unique(p[:64,...,j])[::4],4)[:19])
        if y.ndim==5 and y.shape[-1]==2:
            print("zz",np.round(np.std(y[:1024],(1,2)).mean(0)[:,0],6))
            yy=np.asarray(y[:512,...,0])
            print("hetero",np.mean(yy.std((1,2,3))>1e-5))
    print("inspect",key,flush=True)
def build(root,home):
    z=setup(home)
    with zipfile.ZipFile(z)as q:
        m=json.loads(q.read(BASE+"prepro_info.json"))
        print("json",list(m))
        params=m["prepro_factors"]
        print("units",params["meas_normalisation"],params["target_normalisation"])
        names=[f[len(BASE):]for f in q.namelist()if f.startswith(BASE)and "/test/"not in f and f.endswith(".npy")]
        print("visible",names[:24],flush=True)
    tags=[k+"/"+j for k in ("train","val")for j in ("XPYWm"if k=="val"else"XPYW")]
    with ThreadPoolExecutor(4)as pool:
        rec=dict(zip(tags,pool.map(lambda k:read(z,root,k),tags)))
    for key in ("train","val"):inspect(root,key,rec)
    out=dict(data=rec,source=ar.stamp(z),factors=params["normalisation_factors"])
    f=root/"sealed.json"
    if not f.exists():ar.put(f,out)
    assert ar.get(f)==out
    print("end",ar.stamp(f),flush=True)
if __name__=="__main__":
    home=Path(sys.argv[1])
    root=home/ROOT
    root.mkdir(exist_ok=True)
    build(root,home)
