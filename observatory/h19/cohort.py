"""Build a blind exterior-only population and check overlap with all earlier starts."""
from pathlib import Path
import sys,json
import numpy as np
from ..h15.ranges import read,npfile,write,sha
from ..h18 import cohort as previous
from . import geometry,pressure,pdegym,convection

PLANS=geometry.PLANS
doc=previous.doc
SEED=922831
SIZES=(240,240,200,160,100,100,100)
N=sum(SIZES)


def roster():
    for key,spec in pdegym.PDE.items():
        for i in range(pdegym.START,3504):
            yield key,str(i),1,dict(global_id=i+7008,frame=spec[1]-3)
    for i in convection.FORCED:yield "Forced",str(i),5,dict(index=i,n=5)
    for i in range(20):yield "Volume",str(i),8,dict(index=i,n=8)
    for v in pressure.files():
        yield "materials",v["name"],1,v


def history(h14,h15,h16,h17,h18):
    p,d=previous.previous(h14,h15,h16,h17)
    old=doc(h18/"cohort.json")
    past=set()
    drivers=set()
    volume=set()
    for k,x in old["entries"].items():
        y=x["record"]
        if k.startswith("materials/"):past.add(y["initial"])
        elif k.startswith("forced/"):drivers.update(y["drivers"])
        elif k.startswith("volume/"):volume.add(y["start"])
    if (len(p|past),len(d|drivers),len(volume))!=(2624,440,20):raise ValueError("H18 history")
    return p|past,d|drivers,volume


def items(root):
    for key,i,n,spec in roster():
        base=root/key
        r=doc(base/"proof"/(i+".json"))
        if any(r[k]!=v for k,v in spec.items()):raise ValueError(i)
        f=base/"cache"/(i+".npz")
        if sha(f.read_bytes())!=r["input"]:raise ValueError(f)
        z=read(f)
        if key=="materials":
            if set(z)!={"x","lag"}or list(z["lag"])!=list(geometry.LAGS):raise ValueError("lags")
        elif set(z)!={"x"}:raise ValueError("schema")
        vec=z["x"].reshape(n,13,20,20)
        if vec.dtype!=np.float32 or not np.isfinite(vec).all():raise ValueError("exterior")
        if vec[:,:,5:15,5:15].any():raise ValueError("interior")
        x=geometry.histories(vec)
        if not np.array_equal(x[PLANS[0]][:,:16],x[PLANS[1]][:,:16]):raise ValueError("pilot")
        yield key,i,n,r,x


def permutation():return np.random.default_rng(SEED).permutation(N)


def export(root,h14,h15,h16,h17,h18):
    p,d,v=history(h14,h15,h16,h17,h18)
    wave,force,volume,well=set(),set(),set(),set()
    inp={k:[]for k in PLANS}
    records={}
    starts=set()
    for key in pdegym.PDE:
        for f in (root/key/"training").glob("*.npz"):
            starts.add(str(read(f)["initial"]))
    if len(starts)!=256:raise ValueError(("dev overlap",len(starts)))
    for key,i,n,r,x in items(root):
        sid=key+"/"+i
        if sid in records:raise ValueError(sid)
        if key=="Forced":force.update(r["drivers"])
        elif key=="Volume":volume.add(r["start"])
        elif key=="materials":well.add(r["initial"])
        else:wave.add(r["initial"])
        records[sid]=dict(n=n,record=r)
        for name in PLANS:inp[name].append(x[name])
    counts=list(map(len,(wave,force,volume,well)))
    if counts!=[480,200,20,300]:raise ValueError(counts)
    if p&well or d&force or v&volume or starts&wave:raise ValueError("reuse")
    index=root/"cohort.json"
    write(index,dict(entries=records,sizes=SIZES,units=counts,prior=[len(starts),len(d),len(v),len(p)]))
    labels={}
    for name in PLANS:
        x=np.vstack(inp[name])[permutation()]
        if x.shape!=(N,75)or not np.isfinite(x).all()or x.dtype!=np.float32:raise ValueError("input")
        if len(np.unique(x,axis=0))!=N:raise ValueError("non-distinct")
        for tag,a in ((name,x),("pilot",x[:,:16])):
            f=root/"blind"/(tag+".npz")
            npfile(f,x=a)
            digest=sha(f.read_bytes())
            if tag in labels and labels[tag]!=digest:raise ValueError("pilot")
            labels[tag]=digest
    f=root/"blind"/"manifest.json"
    write(f,dict(n=N,identity=sha(index.read_bytes()),queries=labels))
    print("Registered",N,counts,sha(f.read_bytes()))
if __name__=="__main__":export(*map(Path,sys.argv[1:]))
