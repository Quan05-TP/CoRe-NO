"""Time-matched design comparisons, frozen source split and paired seeds."""
from pathlib import Path
import numpy as np,sys,torch,time,json
from . import fit,panels,reader,trials
def design(stage,slot):
    if stage=="posterior":
        arms=("Dispatch.Soft","Dispatch.NoLaw","Dispatch.NoOdd","Dispatch.Uniform","Dispatch.Blind",
              "Synthesis.Uniform","Synthesis.Joint")
        return ("FourComb","Thermal1Now")[slot%2],arms,780+slot//2,78.,.00135,True
    if stage=="delay":
        arms=("Retarded.Resolved","Retarded.NoBand","Retarded.NoOdd","Retarded.NoDelay",
              "Retarded.NoRange","Synthesis.Uniform","Co.Causal","Synthesis.Joint")
        return ("FourComb","Thermal1Now")[slot%2],arms,3481+slot//2,86.,.00135,True
    if stage=="synth":
        arms=("Synthesis.Joint","Synthesis.Flat","Synthesis.Causal","Synthesis.Rev",
              "Synthesis.Empty","Synthesis.Solo","Synthesis.Pixel","Synthesis.Uniform")
        return trials.LAYOUTS[slot],arms,6520,62.,.0015,False
    if stage=="compare":
        arms=("Synthesis.Joint","Co.Causal","Co.White","Co.Solo","Orbit","Innov.Reverse",
              "Co.Raw","Synthesis.Flat")
        return ("LineEarly","PlateFast","FourComb","Thermal1Now")[slot%4],arms,211+slot//4,85.,.00135,True
    raise ValueError(stage)

def work(root,slot,stage):
    name,arms,seed,cap,rate,anneal=design(stage,slot)
    out=root/stage
    out.mkdir(exist_ok=True)
    fit.seedall(seed)
    view="common" if stage in ("compare","delay","posterior") else "complete"
    data,tests=panels.collect(root,name,view)
    print("loaded",name,seed,flush=True)
    for arm in arms:
        f=out/f"{name}_{seed}_{arm}.json"
        if f.exists():continue
        fit.seedall(seed)
        start=time.monotonic()
        model=reader.make(name,arm,data).cuda()
        r,w,fixed=fit.train(model,data["fit"],data["dev"],seed,arm,cap=cap,
           base=fit.elapsed(start),batch=384,limit=180000,formal=True,fixed_steps=2048,
           warm_lr=rate,anneal=anneal)
        if fixed is None:raise ValueError("missing fixed check")
        r.update(layout=name,view=view,diagnostics=fit.diagnostics(model,tests))
        torch.save(w,f.with_suffix(".pt"))
        model.load_state_dict(fixed)
        r.update(fixed=fit.diagnostics(model,tests))
        f.write_text(json.dumps(r,allow_nan=False))
        print(f.stem,r["steps"],r["chosen"],{k:round(v[0],3)for k,v in r["diagnostics"].items()},flush=True)
        del model,w,fixed
    print("SWEEP COMPLETE",slot,flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):work(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
