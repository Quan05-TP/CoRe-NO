"""Development study of simulator coverage and architecture. No test readers."""
import json,sys,time
from pathlib import Path
import torch
from . import trials,pack,panels,orbit,fit,spectra

def await_inputs(root,slot):
    # One explicit writer. Advisory flock is not necessarily distributed
    # across nodes of a shared filesystem.
    stop=time.monotonic()+1020.
    while time.monotonic()<stop:
        if all((root/"noslip"/f"s{j:02}.{47:04}.npz").exists() for j in range(8)):
            break
        time.sleep(2)
    else:raise TimeoutError("noslip generators")
    if slot==0:
        for name in ("reflect","noslip"):
            pack.build(root,name)
    while time.monotonic()<stop:
        if all((root/"panels"/n/(a+".npy")).is_file()
            for n in ("reflect","noslip") for a in ("meta",*pack.LAYOUTS)):return
        time.sleep(1)
    raise TimeoutError("waiting for completed panels")

def make(name,arm):
    p=pack.layout(name)[:,:3]
    if arm in ("Eight","Thermal","Lattice"):return trials.make(name,arm)
    if arm=="Resonance":return spectra.Advance(p,"Spectra")
    if arm=="Slope":return spectra.Advance(p,"Thermal")
    if arm=="Wide":return orbit.Orbit(p,"Eight",h=224)
    if arm=="WideT":return orbit.Orbit(p,"Thermal",h=224)
    if arm=="Mix":return spectra.Advance(p,"Mix")
    raise ValueError(arm)

def work(root,slot):
    await_inputs(root,slot)
    name=trials.LAYOUTS[slot]
    seed=3384
    dest=root/"boundary"
    dest.mkdir(exist_ok=True)
    for view,arms in (("match",("Eight","Thermal","Lattice")),("complete",
          ("Eight","Thermal","Resonance","Slope","Wide","WideT","Mix"))):
        data,tests=panels.collect(root,name,view)
        print("ready",name,view,[len(x)for x,y in data["fit"]],flush=True)
        for arm in arms:
            f=dest/f"{name}_{view}_{arm}.json"
            if f.exists():continue
            fit.seedall(seed)
            begin=time.monotonic()
            model=make(name,arm).cuda()
            r,w,_=fit.train(model,data["fit"],data["dev"],seed,arm,cap=52.,
                base=fit.elapsed(begin),batch=384,limit=100000)
            r.update(layout=name,view=view,diagnostics=fit.diagnostics(model,tests))
            torch.save(w,f.with_suffix(".pt"))
            f.write_text(json.dumps(r,allow_nan=False))
            print(f.stem,r["steps"],r["chosen"],{k:round(v[0],3)for k,v in r["diagnostics"].items()},flush=True)
            del model,w
        del data,tests
    print("BOUNDARY COMPLETE",slot,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):work(Path(sys.argv[1]),int(sys.argv[2]))
