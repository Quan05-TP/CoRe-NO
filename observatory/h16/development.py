"""One development sweep. Never consult either blind test cohort."""
import gc,time,sys
from pathlib import Path
import numpy as np,torch
from . import blind_protocol as B,supply,decision
from observatory.h15 import pack,panels,fit,formal,mechanism
from observatory.h15.ranges import read,write
from observatory.h15.source import rms,norm

DEV=("Clock.Full","Clock.Static","Clock.NoPhase","Clock.Only","Clock.Single",
     "Evolution.Joint","Evolution.OneScale","Evolution.NoTransport",
     "Synthesis.Joint","Synthesis.Uniform","Dispatch.Soft","Orbit",
     "Packet.Full","Packet.NoStation","Packet.NoSplit","Packet.Flat","Retarded.NoOdd")

def diagnostics(m,x,y):
    z,s=norm(x)
    p=fit.evaluate(m,z)*s
    return mechanism.signed_metrics(p.cpu().numpy()[None],y.cpu().numpy())

def work(root,old,slot,stage="mechanism"):
    if (root/"seal.json").exists() or (root/"labels").exists():raise ValueError("closed")
    dest=root/stage
    dest.mkdir(parents=True,exist_ok=True)
    layout=B.PLANS[slot%2]
    T=read(root/"development"/("thermal_"+layout+".npz"))
    samples={"HeatingDev":(torch.as_tensor(T["x"],device="cuda"),torch.as_tensor(T["y"],device="cuda"))}
    for tag in ("oldAcoustic","oldRB","oldDev"):
        a,b=panels.public(old,layout,tag)
        if a.isfinite().all():samples[tag]=(a,b)
    full=stage!="original"
    mode="both"if full else"original"
    data=supply.load(root,layout,mode)
    for j,arch in enumerate(supply.sources(mode)):
        samples[arch]=data["dev"][j]
    seed=958+slot//2
    settings=DEV if stage=="mechanism"else ("Synthesis.Joint","Clock.Full","Evolution.Joint","Dispatch.Soft")
    for arm in settings:
        file=dest/(B.key(mode,layout,seed,arm)+".json")
        if file.exists():continue
        fit.seedall(seed)
        torch.cuda.synchronize()
        t=time.monotonic()
        model=B.network(layout,arm,data).cuda()
        rec,weights,fixed=B.fitone(model,data,seed,arm,60.,t)
        if fixed is None:raise ValueError("early check")
        with torch.no_grad():
            values={k:diagnostics(model,*v)for k,v in samples.items()}
            model.load_state_dict(fixed)
            init={k:diagnostics(model,*v)for k,v in samples.items()}
        rec.update(slot=slot,mode=mode,layout=layout,values=values,early=init)
        write(file,rec)
        print(layout,arm,rec["steps"],rec["chosen"],round(rec["dev"],5),
              {k:round(d["gain"],2)for k,d in list(values.items())[:4]},flush=True)
        del model,fixed,weights
        gc.collect()
    print("DEVELOPMENT COMPLETE",stage,slot,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        work(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),*sys.argv[4:])
