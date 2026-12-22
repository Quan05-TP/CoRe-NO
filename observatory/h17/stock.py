"""H17 numerical supply. Materialize extra labels once and reuse H16 read-only."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
from observatory.h15 import pack
from observatory.h15.ranges import write
from . import evidence as E,cavity
from .cohort import PLANS

# Alternating acoustic and flow order for every regime. No IDs in input arrays.
META={"corridor":(64,384,17150300),"cavity":(32,256,17120300)}
ALL=E.ORIGINAL+tuple(META)
def sources(regime):
    if regime=="both":return ALL
    if regime=="original":return E.ORIGINAL
    if regime in ("wave","flow"):return ALL[int(regime=="flow")::2]
    if regime=="unforced":return ALL[2:]
    raise KeyError(regime)

def store(dest,key,value):
    f=dest/(key+".npy")
    if not f.exists():
        with f.with_suffix(".pending").open("wb")as g:np.save(g,value)
        f.with_suffix(".pending").replace(f)
    if not np.array_equal(np.load(f,mmap_mode="r"),value):raise ValueError("changed "+str(f))
    return pack.get_digest(f)

def extra(root,src):
    count,bs,base=META[src]
    dest=root/"panels"/src
    dest.mkdir(exist_ok=True,parents=True)
    n=count*bs*8
    y=np.zeros((n,19),"f4")
    x={k:np.empty((n,75),"f4")for k in PLANS}
    hidden=np.empty((n,500),"f4")
    param=[]
    receipts={}
    for i in range(count):
        for slot in range(8):
            f=root/src/f"s{slot:02d}.{i:04d}.npz"
            with np.load(f)as d:
                if int(d["seed"])!=base+8*i+slot:raise ValueError("seed")
                grid=int(d["n"])
                if src=="cavity":
                    if grid!=cavity.config(slot,i)[0] or float(d["wall"])>.0002:
                        raise ValueError("thermal grid or boundary")
                elif grid!=(160,180,200,220,240,260)[(slot+i//4)%6]:
                    raise ValueError("pressure resolution")
                a=(i*8+slot)*bs
                rows=slice(a,a+bs)
                for k in PLANS:x[k][rows]=d[k]
                h=d["hidden"]
                if h.shape!=(bs,5,10,10)or not np.array_equal(h[:,-1,3:7,3:7].reshape(bs,16),d["y"]):
                    raise ValueError("hidden endpoint")
                hidden[rows]=h.reshape(bs,500)
                y[rows,:16]=d["y"]
                y[rows,16:]=[i%16,i,slot]
                param.append(np.column_stack([d["params"],np.broadcast_to([grid,float(d["cadence"])],(bs,2))]))
            receipts[f.name]=pack.get_digest(f)
    if not np.array_equal(x[PLANS[0]][:,:16],x[PLANS[1]][:,:16]):raise ValueError("pilot")
    tags={}
    for key,buf in {**x,"meta":y,"hidden":hidden,"training_audit":np.vstack(param)}.items():
        if not np.isfinite(buf).all():raise ValueError("nonfinite "+key)
        tags[key]=store(dest,key,buf)
    record=dict(arch=src,digests=tags,n=n,files=receipts,
        counts={s:int((y[:,16]==j if j<3 else y[:,16]>=3).sum())for j,s in enumerate(("dev","design","cal","fit"))})
    write(dest/"audit.json",record)
    print("stock",src,n,flush=True)
    return record

def inventory(root,old):
    archive=E.check(old)
    for name in META:archive[name]=extra(root,name)
    write(root/"supply.json",archive)
    print("STOCK COMPLETE",sum(q["n"]for q in archive.values()),pack.get_digest(root/"supply.json"),flush=True)

def load(root,old,name,mode,device="cuda",dense=True):
    out={k:[]for k in ("fit","dev","cal","design")}
    aux={}
    for i,src in enumerate(sources(mode)):
        origin=root if src in META else old
        parts=E.row(origin,src,name,device)
        for k in out:out[k].append(parts[k])
        if dense and src in META:
            base=root/"panels"/src
            m=np.load(base/"meta.npy")[:,16]
            h=np.load(base/"hidden.npy",mmap_mode="r")
            ix=np.nonzero(m>=3)[0]
            a=torch.as_tensor(h[ix],device=device)
            if not torch.equal(a.reshape(-1,5,10,10)[:,-1,3:7,3:7].flatten(1),parts["fit"][1]):
                raise ValueError("wrong train indices")
            aux[i]=a
    out["aux"]=aux
    return out

def supervised(data):
    # A dense label is present only for the two new simulators.
    # Missing training fields are never treated as zero-valued labels.
    rows=[]
    for i,(x,y)in enumerate(data["fit"]):
        if i in data["aux"]:h=data["aux"][i]
        else:h=y.new_zeros(len(y),500)
        rows.append((x,torch.cat([y,h],1)))
    return rows
if __name__=="__main__":inventory(Path(sys.argv[1]),Path(sys.argv[2]))
