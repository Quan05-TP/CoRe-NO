"""Read the six historical banks into fresh paths. Check every matching view."""
from pathlib import Path
import sys,json,time
import numpy as np
from ..h15 import pack,simulate
from ..h15.ranges import write
from ..h18.stock import store
from .geometry import PLANS


def extract(root,raw,old,src):
    dest=root/"panels"/src
    dest.mkdir(exist_ok=True,parents=True)
    record=json.loads((old/"supply.json").read_bytes())[src]
    count,batch,view=pack.SETTINGS[src]
    keys=("meta","Thermal1Now","FourHybrid")
    views=(*keys[1:],"Twelve")
    previous={}
    for key in keys:
        f=old/"panels"/src/(key+".npy")
        if pack.get_digest(f)!=record["digests"][key]:raise ValueError(f)
        previous[key]=np.load(f,mmap_mode="r")
    picks=np.stack([pack.on_grid(pack.layout(k),view)for k in views])
    n=record["n"]
    long=np.empty((n,75),"f4")
    pos=0
    seeds=set()
    for i in range(count):
        for j in range(8):
            f=raw/src/f"s{j:02d}.{i:04d}.npz"
            with np.load(f)as d:
                m=384 if src=="wideflow"and i>=48 else batch
                seed=int(d["seed"])
                if seed in seeds:raise ValueError("seed collision")
                seeds.add(seed)
                x=d["x"]
                y=d["y"]
                # Only scalar readings are used, even in multi-channel files.
                z=x.reshape(m,-1)
                if picks.min()<0 or picks.max()>=z.shape[1]:raise ValueError("plan")
                a=z[:,picks]
                meta=previous["meta"][pos:pos+m]
                if not np.array_equal(meta[:,:16],y) or not (meta[:,16:]==[i%16,i,j]).all():
                    raise ValueError((f,"response or partition"))
                for index,key in enumerate(views[:2]):
                    if not np.array_equal(previous[key][pos:pos+m],a[:,index]):
                        raise ValueError((f,key))
                if not np.isfinite(a).all():raise ValueError("nonfinite")
                long[pos:pos+m]=a[:,-1]
                pos+=m
    if pos!=n or not np.array_equal(long[:,:16],previous[keys[1]][:,:16]):raise ValueError(src)
    tags={k:store(dest,k,a)for k,a in (("Twelve",long),("Thermal1Now",previous["Thermal1Now"]),
                                        ("meta",previous["meta"]))}
    a=dict(arch=src,digests=tags,n=n,counts=record["counts"],old=record["digests"])
    write(dest/"audit.json",a)
    return a


def run(root,raw,old):
    started=time.monotonic()
    out={}
    for name in simulate.MAIN:
        out[name]=extract(root,raw,old,name)
        print(name,out[name]["n"],round(time.monotonic()-started,1),flush=True)
    write(root/"repack.json",out)
    print("REPACKED",sum(row["n"]for row in out.values()),flush=True)
if __name__=="__main__":run(*map(Path,sys.argv[1:]))
