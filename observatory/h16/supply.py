"""Render uniform common panels for every estimator and evaluation regime."""
from pathlib import Path
import numpy as np,torch,sys,json
from .cases import PLANS
from observatory.h15 import pack,panels,simulate
from observatory.h15.ranges import write,read
NAMES=(*simulate.MAIN,"scatter","heated")
STAGES=("fit","dev","cal","design")
def extra(root,name,count=48,bs=256):
    x={k:[]for k in PLANS}
    meta=[]
    seeds=set()
    for i in range(count):
        for slot in range(8):
            f=root/name/f"s{slot:02d}.{i:04d}.npz"
            with np.load(f)as d:
                n=int(d["seed"])
                if n in seeds or n!=(16000800 if name=="heated"else 26002400)+8*i+slot:
                    raise ValueError("seed")
                seeds.add(n)
                for k in PLANS:x[k].append(d[k])
                if not np.array_equal(x[PLANS[0]][-1][:,:16],x[PLANS[1]][-1][:,:16]):
                    raise ValueError("pilot")
                if name=="heated"and float(d["wall"])>.0001:raise ValueError("plate")
                meta.append(np.column_stack([d["y"],np.broadcast_to([i%16,i,slot],(bs,3))]))
    x["meta"]=meta
    dest=root/"panels"/name
    dest.mkdir(exist_ok=True,parents=True)
    tags={}
    for k,v in x.items():
        a=np.vstack(v).astype("f4")
        if not np.isfinite(a).all() or a.shape!=(count*8*bs,19 if k=="meta"else 75):
            raise ValueError("shape")
        f=dest/(k+".npy")
        if not f.exists():
            with f.with_suffix(".pending").open("wb")as g:np.save(g,a)
            f.with_suffix(".pending").replace(f)
        if not np.array_equal(a,np.load(f)):raise ValueError("changed")
        tags[k]=pack.get_digest(f)
    write(dest/"audit.json",dict(arch=name,digests=tags,n=len(a),
          counts={k:int((a[:,16]==j).sum()if j<3 else (a[:,16]>=3).sum())
                  for j,k in enumerate(("dev","design","cal","fit"))}))
    print("packed",name,len(a),flush=True)

def inventory(root):
    out={}
    for n in NAMES:
        folder=root/"panels"/n
        m=json.loads((folder/"audit.json").read_bytes())
        if m["arch"]!=n:raise ValueError(n)
        for k,v in m["digests"].items():
            if pack.get_digest(folder/(k+".npy"))!=v:raise ValueError((k,v))
        out[n]=m
    write(root/"supply.json",out)
    print("SUPPLY COMPLETE",sum(d["n"]for d in out.values()),flush=True)
def sources(mode):
    if mode=="both":return NAMES
    if mode=="original":return NAMES[:6]
    if mode in panels.FAMILIES:return NAMES[panels.FAMILIES.index(mode)::2]
    raise ValueError(mode)
def load(root,layout,mode="both",device="cuda"):
    d=panels.dataset(root,layout,"common","both"if mode=="original"else mode,device)
    if mode=="original":return d
    for name in sources(mode):
        if name not in NAMES[6:]:continue
        x,y,m=panels.rows(root,name,layout,device)
        for j,k in enumerate(("dev","design","cal","fit")):
            idx=torch.where(m==j if j<3 else m>=3)[0]
            if j==0:idx=idx[torch.linspace(0,len(idx)-1,4096,device=device).long()]
            d[k].append((x[idx],y[idx]))
    return d
if __name__=="__main__":
    root=Path(sys.argv[1])
    for name in NAMES[6:]:extra(root,name)
    inventory(root)
