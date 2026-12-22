"""Match train sources for acquisition arms, including scalar/vector plans."""
from pathlib import Path
import sys,time,json,numpy as np,torch
from . import pack,aperture,panels,multi,orbit,fit,spectra,trials,coherence,innovation
NAMES=tuple(aperture.MENU)+trials.LAYOUTS+("WClose","WSix","UClose","InwardSix","InwardClose","Drift","Joint","UEcho","WEcho","Normal1Retarded","Normal2Retarded")
assert len(NAMES)==40

def make(name,kind):
    p=pack.layout(name)
    if np.any(p[:,3]):return multi.make(name,kind)
    if kind=="Sym":return orbit.Orbit(p[:,:3],"Eight",h=160)
    if kind=="Thermal":return orbit.Orbit(p[:,:3],"Thermal",h=160)
    raise ValueError(kind)

def run(root,slot,stage="screen"):
    dest=root/stage
    dest.mkdir(exist_ok=True)
    seed=6185
    for name in NAMES[slot::8]:
        data,tests=panels.collect(root,name,"pair")
        print("loaded",name,flush=True)
        for arm in ("Sym","Thermal"):
            f=dest/f"{name}_{arm}.json"
            if f.exists():continue
            fit.seedall(seed)
            start=time.monotonic()
            model=make(name,arm).cuda()
            rec,w,_=fit.train(model,data["fit"],data["dev"],seed,arm,cap=42.,
                    base=fit.elapsed(start),batch=384,limit=100000)
            rec.update(layout=name,view="pair",diagnostics=fit.diagnostics(model,tests))
            torch.save(w,f.with_suffix(".pt"))
            f.write_text(json.dumps(rec,allow_nan=False))
            print(f.stem,rec["steps"],{k:round(v[0],3)for k,v in rec["diagnostics"].items()},flush=True)
            del model,w
        del data,tests
    print("SCREEN COMPLETE",slot,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
