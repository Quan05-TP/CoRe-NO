"""Consolidate source splits at fixed apertures. No labels from public panels."""
import json,hashlib,os,time,sys
import numpy as np
from pathlib import Path
from . import paired,plans,multi

def layout(name):
    if name in multi.NAMES:
        return multi.MENU[name]
    p=paired.MENU[name]if name in paired.NAMES else plans.MENU[name]
    return np.column_stack([p,np.zeros(len(p),int)])

def on_grid(plan,grid):
    if grid=="multi":return multi.index(plan)
    if np.any(plan[:,3]):return None
    sites=paired.SITES if grid=="wide" else plans.SITES
    if not all((sites==p).all(1).any()for p in plan[:,:2]):return None
    return np.array([plans.LAGS.index(-t)*len(sites)+np.where((sites==[a,b]).all(1))[0].item()
                      for a,b,t,c in plan])

# Different simulation seeds across all six archives.
SETTINGS={"wave":(128,1024,"base"),"flow":(92,512,"base"),
          "widewave":(64,1024,"wide"),"wideflow":(64,512,"wide"),
          "transport":(128,512,"multi"),"thermalV":(48,512,"multi"),
          "reflect":(192,512,"multi"),"noslip":(48,384,"multi")}
LAYOUTS=("PlateFast","Thermal1Now","Thermal2Now","LineEarly","PlanEarly","Edge1",
         "FourComb","Normal2Retarded","Plates0","Normal1Retarded",
         "WClose","WSix","UClose","Joint","Drift","InwardClose","InwardSix","WEcho","UEcho")
def get_digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk=f.read(1<<21)
            if not chunk:break
            h.update(chunk)
    return h.hexdigest()

def build(root,archive,layouts=LAYOUTS):
    count,bs,view=SETTINGS[archive]
    start=time.monotonic()
    target=root/"panels"/archive
    target.mkdir(exist_ok=True,parents=True)
    names=[n for n in layouts if on_grid(layout(n),view)is not None and not (target/(n+".npy")).exists()]
    if not names:
        print("present",archive,flush=True)
        return
    picks=np.stack([on_grid(layout(n),view)for n in names])
    def size(k):
        if (archive=="wideflow"and k>=48) or (archive=="flow"and k>=52):
            return 384
        return bs
    total=8*sum(size(k)for k in range(count))
    out={n:np.lib.format.open_memmap(target/(n+".tmp"),mode="w+",dtype=np.float32,
                 shape=(total,75)) for n in names}
    meta=np.empty((total,19),dtype="f4")
    ids=set()
    pos=0
    for k in range(count):
        for j in range(8):
            f=root/archive/f"s{j:02d}.{k:04d}.npz"
            with np.load(f)as d:
                n=size(k)
                key=int(d["seed"])
                if key in ids or n!=len(d["x"]):raise ValueError(f)
                ids.add(key)
                x=d["x"]
                if archive=="flow" and "background" not in d:
                    from .rolls import weights
                    w=int(d["n"])
                    z=weights(w//2,"cpu").numpy()@((np.arange(w//2)+.5)/w)
                    x=x-z[plans.SITES[:,1]].astype("f4")
                z=x.reshape(n,-1)
                if view=="multi":z=np.column_stack([z,d["velocity"].reshape(n,-1)])
                if not np.isfinite(z).all()or not np.isfinite(d["y"]).all():raise ValueError("nonfinite")
                meta[pos:pos+n,:16]=d["y"]
                meta[pos:pos+n,16:]=k%16,k,j
                vals=z[:,picks]
                for i,name in enumerate(names):
                    out[name][pos:pos+n]=vals[:,i]
                pos+=n
    assert pos==total
    if not (target/"meta.npy").exists():
        np.save(target/"meta.npy",meta)
    elif not np.array_equal(meta,np.load(target/"meta.npy")):raise ValueError("response ordering")
    for name in names:
        out[name].flush()
        del out[name]
        (target/(name+".tmp")).replace(target/(name+".npy"))
    print("PACKED",archive,names,total,round(time.monotonic()-start,2),flush=True)

if __name__=="__main__":
    for archive in sys.argv[2:]:build(Path(sys.argv[1]),archive)
