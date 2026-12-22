"""Regenerate numerical priors on a clean shared disk, one slot per card."""
from pathlib import Path
import json,sys,time
from . import pack,contrast,waves,rolls,riemann,protocol as P
from .ranges import write
import numpy as np

MAIN=("widewave","wideflow","transport","thermalV","reflect","noslip")
EXTRA=("wave","flow")

def simulate(root,slot,archive):
    if slot not in range(8):raise ValueError("invalid slot")
    if archive=="widewave":
        waves.simulate(root,slot,32,1024,240,0,1)
        waves.simulate(root,slot,32,1024,180,32,1)
    elif archive=="wideflow":
        rolls.simulate(root,slot,48,512,64,0,1)
        rolls.simulate(root,slot,16,384,96,48,1)
    elif archive=="transport":
        riemann.main(root,slot,88,512,200,0)
        riemann.main(root,slot,40,512,260,88)
    elif archive=="thermalV":
        for k in range(3):rolls.simulate(root,slot,16,512,64,16*k,2,k)
    elif archive=="reflect":contrast.simulate(root,slot,192,512,260)
    elif archive=="noslip":rolls.simulate(root,slot,48,384,80,0,3)
    elif archive=="wave":
        waves.simulate(root,slot,80,1024,160,0,0)
        waves.simulate(root,slot,48,1024,200,80,0)
    elif archive=="flow":
        rolls.simulate(root,slot,52,512,64,0,0)
        rolls.simulate(root,slot,40,384,96,52,0)
    else:raise ValueError(archive)

def audit(root,names):
    pin={}
    counts={}
    seeds={}
    for arch in names:
        path=root/"panels"/arch
        keys=P.ACQUISITION if pack.SETTINGS[arch][2]=="multi" else P.PLANS
        for k in (*keys,"meta"):
            f=path/(k+".npy")
            pin[str(f.relative_to(root))]=pack.get_digest(f)
        m=np.load(path/"meta.npy",mmap_mode="r")
        counts[arch]=dict(fit=int((m[:,16]>=3).sum()),dev=int((m[:,16]==0).sum()),
                          design=int((m[:,16]==1).sum()),cal=int((m[:,16]==2).sum()))
        for f in (root/arch).glob("s*.npz"):
            b=int(f.stem[4:])
            with np.load(f)as d:seed=int(d["seed"])
            if seed in seeds and seeds[seed]!=b%16:raise ValueError("split leakage")
            seeds[seed]=b%16
    write(root/"source.json",dict(files=pin,counts=counts,unique_seeds=len(seeds)))
    print("archive pins",len(pin),counts,flush=True)

def gather(root,names):
    # One writer, after all generation workers are finished.
    for n in names:
        pack.build(root,n)
        pack.verify(root,n)
    audit(root,names)

if __name__=="__main__":
    root=Path(sys.argv[1])
    names=sys.argv[3:] or MAIN
    if sys.argv[2]=="pack":gather(root,names)
    elif sys.argv[2]=="audit":audit(root,names)
    else:
        s=int(sys.argv[2])
        for name in names:simulate(root,s,name)
