"""A compact propagation control with numerical and analytic sources."""
import random,time,sys
from pathlib import Path
import torch
from .budget import configure,fit,report,digest,purge
from .small import examples,score
from .earlier import thermal
from .numeric_study import draw_source
from .source import SEEDS
from .adapt import mixed

COMMON=("SingleHead","EnergyOnly","NoProduct","DeepHead","NoShrink","Relay","NoAlignment",
        "NoExchange","RelayEnergy","RelayWide","RelayPlain","Transport","NoCarrier")


def trial(dest,slot,archive,prev,sim):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    for _ in range(5000):
        text=(prev/f"lane{slot}.log").read_text()
        if "end "+str(slot)in text or "Traceback (" in text:break
        time.sleep(2.)
    else:raise TimeoutError(slot)
    panel=examples(archive)
    panel["Layer"]=thermal(sim.parent/"Boussinesq52")
    a=draw_source(sim,slot,1)
    b=draw_source(sim,slot,2)
    src=mixed("Base",stage=15,n=512)
    seed=SEEDS[slot]-70000
    data=torch.cat([a,b,src])
    stamp=digest(data)
    todo=list(COMMON)
    random.Random(1601+slot).shuffle(todo)
    for kind in todo:
        target=dest/f"{kind}{slot}.json"
        if target.exists():continue
        purge()
        print("begin",slot,kind,flush=True)
        model,stats,states=fit(kind,data,seed,limit=95.,steps=24576)
        results={}
        for clock in ("fixed","time"):
            model.load_state_dict(states[clock])
            results[clock]=score(model,panel)
        report(target,dict(stats=stats,scores=results,bank=stamp))
        print("done",slot,kind,flush=True)
        del states,model
    print("end",slot,flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
