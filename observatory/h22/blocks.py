"""Intervention blocks. For every block vary excitation and evolution law independently."""
from pathlib import Path
import sys,hashlib,time,json
import numpy as np

def fold(i,name=None):
    if i<0:raise ValueError(i)
    if name=="slab" and i<32:return ("dev","cal","design","confirm")[(i+i//8)%4]
    if name=="slab":return "fit"
    if name=='bumpforce':return ("dev","cal","design","confirm")[i%4] if i<32 else "fit"
    return ("dev","cal","design","confirm")[i] if i<4 else "fit"

def wave(root,layer,start,count,bs=256):
    from . import crosswave as C
    name="strata"if layer else "bumps"
    start_time=time.monotonic()
    for i in range(start,start+count):
        rows=[]
        flag=[]
        path=root/name/f"{i:04d}.npz"
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError(path)
        n=(80,100,120,100)
        seeds=np.arange(bs,dtype="i8")+i*bs+(33613225 if layer else 34216527)
        for j,s in enumerate(seeds):
            u,f=C.simulate(s,layer,n[j%4])
            rows.append(u)
            flag.append(f)
        x,d=C.project(np.concatenate(rows))
        np.savez(path,x=x,d=d,seed=seeds,flag=np.array(flag),n=np.resize(n,bs))
        if i%4==3 or i==start+count-1:print(name,i+1,len(x),round(time.monotonic()-start_time,1),flush=True)

def load(path):
    with np.load(path,allow_pickle=False)as z:return {k:z[k]for k in z}

def access(root,source,key):
    if key not in ("fit","dev","cal","design"):raise ValueError(key)
    files=[f for f in sorted((root/source).glob("*.npz"))if fold(int(f.stem),source)==key]
    return files

def audit(root,name,count):
    h=hashlib.sha256()
    seeds=set()
    geom=np.arange(100).reshape(10,10)[3:7,3:7].ravel()+400
    sizes={}
    for i in range(count):
        path=root/name/f"{i:04d}.npz"
        h.update(path.read_bytes())
        v=load(path)
        r=len(v["seed"])
        x=v["x"]
        d=v["d"]
        if (x.shape!=(4*r,140)or d.shape!=(4*r,500)or len(v["flag"])!=r or
            not np.array_equal(d[:,geom],x[:,124:])or np.unique(x[:,:16],axis=0).shape[0]!=len(x)
            or not np.isfinite(x).all()or not np.isfinite(d).all()):raise ValueError((name,i,"field"))
        if name=="slab" and int(v["unit"])!=35463202+i:raise ValueError(i)
        seeds.update(v["seed"])
        sizes[fold(i,name)]=sizes.get(fold(i,name),0)+r
    if len(seeds)!=sum(sizes.values()):raise ValueError("seeds")
    print(name,h.hexdigest(),sizes,flush=True)
    return seeds

if __name__=="__main__":
    mode,root=sys.argv[1],Path(sys.argv[2])
    if mode=="wave":
        for flag in (True,False):wave(root,flag,*map(int,sys.argv[3:]))
    elif mode=="audit":
        used=set()
        for arg in sys.argv[3:]:
            n,b=arg.split("/")
            s=audit(root,n,int(b))
            if used&s:raise ValueError("overlap")
            used.update(s)
    else:raise ValueError(mode)
