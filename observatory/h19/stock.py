"""One common bank on both layouts, including two origins per new trajectory."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from ..h15 import pack,simulate
from ..h15.ranges import write
from ..h17 import evidence as E,cavity
from ..h18.stock import store
from . import wave,labyrinth,plumes,closed,plates
from .geometry import PLANS

# Alternating wave and heat sources. Training does not use solver tags.
PAIRED={"strata":(wave.NSTEPS,2*wave.BATCH,wave.BASE["strata"]),
        "rolls":(plates.NSTEPS,2*plates.BATCH,plates.BASE),
        "bumps":(wave.NSTEPS,2*wave.BATCH,wave.BASE["bumps"]),
        "plumes":(plumes.NSTEPS,2*plumes.BATCH*plumes.VIEWS,plumes.BASE),
        "labyrinth":(labyrinth.NSTEPS,2*labyrinth.BATCH,labyrinth.BASE),
        "closed":(closed.NSTEPS,2*closed.BATCH,closed.BASE)}
META=PAIRED
ORIGINAL=tuple(simulate.MAIN)
ALL=ORIGINAL+tuple(PAIRED)

def sources(regime):
    if regime=="both":return ALL
    if regime=="original":return ORIGINAL
    if regime in ("wave","flow"):return ALL[int(regime=="flow")::2]
    if regime=="omit":return ORIGINAL+("labyrinth","closed")
    if regime=="only":return tuple(PAIRED)
    raise KeyError(regime)

def source_root(root,old,src):
    if src not in ALL:raise ValueError(src)
    return root

def check(d,src,slot,i,mix=True):
    grid=int(d["n"])
    dt=float(d["cadence"])
    if src=="rolls" and mix and plates.stationary(slot,i):
        from . import pulse
        n=pulse.check(d,slot,i,True,mixed=True)
    elif src=="rolls":
        n,s,_,half,_,gap=plates.settings(slot,i)
        if (str(d["schema"]),int(d["half"]),dt)!=(plates.schema(slot,i),half,gap/s):
            raise ValueError("thermal metadata")
    elif src=="plumes":
        n,_,tick,gap,burn=plumes.config(slot,i)
        if (float(d["dt"]),int(d["burn"]),dt)!=(tick,burn,tick*gap):raise ValueError("time")
        if float(d["div"])>.0001 or float(d["peak"])>2.5 or int(d["count"]):raise ValueError("slab")
    elif src=="closed":
        n,s,_=cavity.config(slot,i)
        if float(d["dt"])!=.5/s:raise ValueError("closed")
    elif src=="labyrinth":
        n,cut,interval=labyrinth.config(slot,i)
        if (int(d["cut"]),dt,bool(d["thick"]))!=(cut,interval,(slot+5*i)%8<6):raise ValueError("wall")
    elif src in wave.BASE:
        n,cut,interval=wave.config(src,slot,i)
        if (int(d["cut"]),dt,int(d["steps"]))!=(cut,interval,wave.substeps(n,interval)):
            raise ValueError("wave timestep")
    else:raise ValueError(src)
    if grid!=n or not np.isfinite(dt) or dt<=0:raise ValueError("grid")
    if "wall"in d and not 0<=float(d["wall"])<=.0002:raise ValueError("boundary")
    return grid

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
                origin=base
                if src=="rolls"and plates.stationary(slot,i):
                    from . import pulse
                    origin=pulse.BASE
                if int(d["seed"])!=origin+8*i+slot:raise ValueError("seed")
                grid=check(d,src,slot,i)
                a=(i*8+slot)*bs
                rows=slice(a,a+bs)
                for k in PLANS:x[k][rows]=d[k]
                h=d["hidden"]
                if h.shape!=(bs,5,10,10)or not np.array_equal(h[:,-1,3:7,3:7].reshape(bs,16),d["y"]):
                    raise ValueError("hidden endpoint")
                for k in PLANS:
                    if not np.array_equal(x[k][rows][::2,:8],x[k][rows][1::2,8:16]):
                        raise ValueError("view alignment")
                if not np.array_equal(h[::2,2:],h[1::2,1:4]):raise ValueError("hidden alignment")
                hidden[rows]=h.reshape(bs,500)
                y[rows,:16]=d["y"]
                y[rows,16:]=[i%16,i,slot]
                cadence=float(d["cadence"])*float(d["schedule"][0])if "schedule"in d else float(d["cadence"])
                param.append(np.column_stack([d["params"],np.broadcast_to([grid,cadence],(bs,2))]))
                if not np.array_equal(d["params"][::2],d["params"][1::2]):raise ValueError("mismatched parameters")
                if src=="plumes"and np.diff(d["params"].reshape(-1,2*plumes.VIEWS,3),axis=1).any():
                    raise ValueError("mixed volumes")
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
    archive=json.loads((root/"repack.json").read_bytes())
    if set(archive)!=set(ORIGINAL):raise ValueError("prior")
    for key,desc in archive.items():
        base=source_root(root,old,key)
        for field,tag in desc["digests"].items():
            if pack.get_digest(base/"panels"/key/(field+".npy"))!=tag:raise ValueError(key)
    for name in PAIRED:archive[name]=extra(root,name)
    write(root/"supply.json",archive)
    print("STOCK COMPLETE",sum(q["n"]for q in archive.values()),pack.get_digest(root/"supply.json"),flush=True)

def load(root,old,name,mode,device="cuda",dense=True):
    out={k:[]for k in ("fit","dev","cal","design")}
    aux={}
    for i,src in enumerate(sources(mode)):
        origin=source_root(root,old,src)
        parts=E.row(origin,src,name,device)
        for k in out:out[k].append(parts[k])
        if dense and src in META:
            base=origin/"panels"/src
            m=np.load(base/"meta.npy")[:,16]
            h=np.load(base/"hidden.npy",mmap_mode="r")
            ix=np.nonzero(m>=3)[0]
            a=torch.as_tensor(h[ix],device=device)
            if not torch.equal(a.reshape(-1,5,10,10)[:,-1,3:7,3:7].flatten(1),parts["fit"][1]):
                raise ValueError("wrong train indices")
            aux[i]=a
    out["aux"]=aux
    return out

if __name__=="__main__":inventory(Path(sys.argv[1]),Path(sys.argv[2]))
