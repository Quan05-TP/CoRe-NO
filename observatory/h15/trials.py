"""Out-of-solver transfer test using development records only."""
import json,sys,time,torch
from pathlib import Path
from . import panels,pack,orbit,fit,fields,quotient
LAYOUTS=("Thermal1Now","Thermal2Now","Edge1","PlanEarly","LineEarly","FourComb","PlateFast","Plates0")
def make(name,kind):
    p=pack.layout(name)[:,:3]
    if kind=="Lattice":return fields.Lattice(p)
    if kind in ("Phase","Full","DualGate"):return quotient.Quotient(p,kind)
    return orbit.Orbit(p,kind)
def work(root,slot,stage="trials"):
    target=root/stage
    target.mkdir(exist_ok=True)
    seed=661
    name=LAYOUTS[slot]
    variants=("Eight","Thermal","Lattice")
    views=("all","last","first")
    if stage=="spectra":
        views=("all",)
        variants=("Spectra","Thermal","Mix","Empty","Strict","NoCross","NoRotation","Frozen")
    for view in views:
        data,tests=panels.collect(root,name,view)
        print("ready",slot,name,view,[len(x)for x,y in data["fit"]],flush=True)
        for kind in variants:
            f=target/f"{name}_{view}_{kind}.json"
            if f.exists():continue
            fit.seedall(seed)
            start=time.monotonic()
            if stage=="spectra":
                from .spectra import Advance
                m=Advance(pack.layout(name)[:,:3],kind).cuda()
            else:m=make(name,kind).cuda()
            record,w,_=fit.train(m,data["fit"],data["dev"],seed,kind,cap=46.,
                base=fit.elapsed(start),batch=384,limit=128000)
            record.update(layout=name,view=view,diagnostics=fit.diagnostics(m,tests))
            torch.save(w,f.with_suffix(".pt"))
            f.write_text(json.dumps(record,allow_nan=False))
            print(name,view,kind,record["steps"],record["chosen"],
                 {k:round(v[0],3)for k,v in record["diagnostics"].items()},flush=True)
            del m,w
        del data,tests
    print("TRIALS COMPLETE",slot,flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        work(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
