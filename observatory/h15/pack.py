"""Consolidate source splits at fixed apertures. No labels from public panels."""
import json,hashlib,os,time,sys
import numpy as np
from pathlib import Path
from . import paired,plans,multi,aperture

def layout(name):
    if name in multi.NAMES:
        return multi.MENU[name]
    if name in aperture.MENU:p=aperture.MENU[name]
    else:p=paired.MENU[name]if name in paired.NAMES else plans.MENU[name]
    return np.column_stack([p,np.zeros(len(p),int)])

def on_grid(plan,grid):
    if grid=="multi":return multi.index(plan)
    if np.any(plan[:,3]):return None
    sites=paired.SITES if grid=="wide" else plans.SITES
    if not all((sites==p).all(1).any()for p in plan[:,:2]):return None
    return np.array([plans.LAGS.index(-t)*len(sites)+np.where((sites==[a,b]).all(1))[0].item()
                      for a,b,t,c in plan])

# Seeds are distinct within each archive. The two multi-channel archive
# pairs reuse some numbers across wave/flow, strictly within partition.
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

def verify(root,archive,layouts=LAYOUTS):
    """Read back every selected value and label, including the batch split."""
    count,bs,view=SETTINGS[archive]
    target=root/"panels"/archive
    names=[n for n in layouts if on_grid(layout(n),view)is not None]
    idx=np.stack([on_grid(layout(n),view)for n in names])
    panels=[np.load(target/(n+".npy"),mmap_mode="r")for n in names]
    meta=np.load(target/"meta.npy")
    pos=0
    max_wall=0.
    for k in range(count):
        for j in range(8):
            with np.load(root/archive/f"s{j:02}.{k:04}.npz")as d:
                x=d["x"]
                n=len(x)
                if "wall_residual" in d:max_wall=max(max_wall,float(d["wall_residual"]))
                if archive=="flow" and "background"not in d:
                    from .rolls import weights
                    w=int(d["n"])
                    z=weights(w//2,"cpu").numpy()@((np.arange(w//2)+.5)/w)
                    x=x-z[plans.SITES[:,1]].astype("f4")
                v=x.reshape(n,-1)
                if view=="multi":v=np.column_stack((v,d["velocity"].reshape(n,-1)))
                for a,p in zip(panels,idx):
                    if not np.array_equal(a[pos:pos+n],v[:,p]):raise ValueError((archive,j,k,"reading"))
                if (not np.array_equal(meta[pos:pos+n,:16],d["y"])or
                       np.any(meta[pos:pos+n,16:]!=[k%16,k,j])):raise ValueError((archive,j,k,"label"))
                pos+=n
    if not all(len(a)==pos for a in [*panels,meta]):raise ValueError("length")
    print("PACK VERIFIED",archive,pos,len(names),max_wall,flush=True)
