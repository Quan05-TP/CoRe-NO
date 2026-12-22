"""Development-only tests of spatial direction and causal preconditioning."""
import json,sys,time
from pathlib import Path
import torch
from . import fit,innovation,pack,panels,trials

def build(data,name,variant,group,width=160):
    g=innovation.products(data["fit"])
    return innovation.Innovation(pack.layout(name)[:,:3],g,variant,width,group)

def work(root,slot,stage="separate"):
    out=root/stage
    out.mkdir(exist_ok=True)
    seed=27873 if stage!="bridge" else 4765
    name=trials.LAYOUTS[slot]
    units=8 if slot in (2,3,4,5)else 4
    data,tests=panels.collect(root,name,"complete")
    print("loaded",name,units,flush=True)
    order=("Causal","Base","White","Inward","All","Reverse","Spectral")
    if stage=="coherence":order=("Causal","Pair","Raw","White","Solo","Odd","Even","Cosine")
    if stage=="bridge":order=("Both","Real","Bare","Point","Reverse","Direct","Full","Unseen")
    for arm in order:
        f=out/f"{name}_{units}_{arm}.json"
        if f.exists():continue
        fit.seedall(seed)
        start=time.monotonic()
        if stage=="bridge":
            from . import reconstruct
            model=reconstruct.Bridge(pack.layout(name),innovation.products(data["fit"]),units,arm).cuda()
        elif stage=="coherence":
            from . import coherence
            model=coherence.Coherence(pack.layout(name)[:,:3],innovation.products(data["fit"]),arm,units).cuda()
        else:model=build(data,name,arm,units).cuda()
        record,w,_=fit.train(model,data["fit"],data["dev"],seed,arm,cap=55.,
            base=fit.elapsed(start),batch=384,limit=100000)
        record.update(layout=name,view="complete",diagnostics=fit.diagnostics(model,tests))
        torch.save(w,f.with_suffix(".pt"))
        f.write_text(json.dumps(record,allow_nan=False))
        print(f.stem,record["steps"],record["chosen"],{k:round(v[0],3)for k,v in record["diagnostics"].items()},flush=True)
        del model,w
    print("SEPARATE COMPLETE",slot,flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):work(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
