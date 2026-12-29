"""Create the four required earlier simulation banks without any test archives."""
import sys,io
from pathlib import Path
import torch
import numpy as np
from reach53 import archive as ar
from reach53 import aperture_source as a,frontier_source as f,disjoint_source as d,medium_source as m
from reach53.budget import configure
from .sources import create


def write(p,v):
    b=io.BytesIO()
    np.save(b,v.cpu().numpy(),allow_pickle=False)
    ar.write(p,b.getvalue())
    return ar.stamp(p)


def run(home,i):
    configure()
    assert i in range(8) and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.72)
    a.materialize(home/"aperture53a"/"source",i,0)
    base=home/"forge53a"
    path=base/f"trial0_{i}.npy"
    doc=path.with_suffix(".json")
    if not doc.is_file():
        data=f.generate(0,i)
        ar.put(doc,dict(stage=0,slot=i,count=f.COUNT,groups=f.REGIMES,sha=write(path,data)))
        del data
    assert ar.stamp(path)==ar.get(doc)["sha"]
    for stage in (0,1,2,3):
        base=home/"medium55a"
        path=base/f"{m.ROLES[stage]}{i}.npy"
        doc=path.with_suffix(".json")
        if not doc.exists():
            v=m.generate(stage,i)
            ar.put(doc,dict(slot=i,stage=stage,role=m.ROLES[stage],rows=m.ROWS,seed=m.seedof(stage,i),
                             sha=write(path,v)))
            del v
        m.verify(base,i,stage)
        if stage:
            d.write(home/"src55a",i,stage)
            d.verify(home/"src55a",i,stage)
        print("bank",i,stage,flush=True)
    create(home,i)
    print("end",i,flush=True)


if __name__=="__main__":run(Path(sys.argv[3]),int(sys.argv[2]))
