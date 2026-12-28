"""Use identical shape supervision across all controls, two budgets, H52 development."""
import torch
import random
from pathlib import Path
import time, sys, traceback
from .budget import fit, report, configure, purge, digest
from .source import SEEDS
from .adapt import mixed
from .small import examples, score

BASE = ("SingleHead", "EnergyOnly", "NoProduct", "Bridge", "NoModes", "DeepHead", "Flow",
        "NoCorrelation", "NoPhase", "NoShrink", "NoTransfer", "RawGate", "Power", "SharedFlow")
OTHER = ("SingleHead", "EnergyOnly", "NoModes", "Flow", "NoCorrelation", "NoShrink", "DeepHead")


def study(dest,slot,old,after):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    panel=examples(old)
    for _ in range(1200):
        if (after/f"lane{slot}.log").is_file():
            log=(after/f"lane{slot}.log").read_text()
            if "end "+str(slot) in log or 'Traceback (' in log:break
        time.sleep(2.)
    else:raise TimeoutError(slot)
    seed=SEEDS[slot]-30000
    m=("Base","Hybrid","Varied")
    order=m[slot%3:]+m[:slot%3]
    for shift in order:
        todo=list(BASE if shift=="Base" else OTHER)
        random.Random(53416+slot).shuffle(todo)
        paneldir=dest/shift
        paneldir.mkdir(exist_ok=True)
        print("bank",shift,slot,flush=True)
        train=mixed(shift,stage=7,n=1024)
        h=digest(train)
        for kind in todo:
            out=paneldir/f"{kind}{slot}.json"
            if out.exists():continue
            purge()
            try:
                net,stats,states=fit(kind,train,seed,limit=50.,steps=16384,batch=128)
                vals={}
                for k in ("time","fixed"):
                    net.load_state_dict(states[k])
                    vals[k]=score(net,panel)
                report(out,dict(stats=stats,scores=vals,bank=h))
                print("done",kind,shift,slot,flush=True)
                del net,stats,states
            except Exception:
                traceback.print_exc()
                (out.with_suffix(".error")).write_text(traceback.format_exc())
                if len(list(paneldir.glob("*"+str(slot)+".error")))>1:raise
        del train
    print("end",slot,flush=True)


if __name__=="__main__":
    study(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
