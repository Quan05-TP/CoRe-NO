"""Measure signed propagation and the amplitude ceiling on known development data."""
import time,random,sys
from pathlib import Path
import torch
from .budget import configure, fit, report, digest, purge
from .source import SEEDS
from .diagnose import panel_stats
from .adapt import mixed
from .small import examples
from .numeric_study import draw_source

PRIMARY=("Transport","NoRotation","FixedWaves","NoCarrier","IndependentHead",
         "NoOffset","DirectCarrier","Diffuse","LocalFrame","EvenTransport",
         "SingleHead","EnergyOnly","DeepHead","NoModes")
SECOND=("Transport","NoCarrier","IndependentHead","SingleHead","EnergyOnly","DeepHead")


def trial(dest,slot,old,prev,directory):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    panel=examples(old)
    for _ in range(4500):
        text=(prev/f"lane{slot}.log").read_text()
        if "end "+str(slot) in text or "Traceback (" in text:break
        time.sleep(2.)
    else:raise TimeoutError(slot)
    seed=SEEDS[slot]-60000
    base=mixed("Base",stage=11,n=768)
    # Keep sample count fixed in the distinct alternate source split.
    merged=torch.cat([draw_source(directory,slot,1),draw_source(directory,slot,2),
                      base[:262144]])
    assert merged.shape==base.shape
    for variant in (["Base","Merged"][::1 if slot%2 else -1]):
        data=base if variant=="Base" else merged
        stamp=digest(data)
        agenda=list(PRIMARY if variant=="Base"else SECOND)
        random.Random(7700+slot).shuffle(agenda)
        folder=dest/variant
        folder.mkdir(exist_ok=True)
        for k in agenda:
            path=folder/f"{k}{slot}.json"
            if path.exists():continue
            purge()
            print("begin",slot,variant,k,flush=True)
            model,stats,states=fit(k,data,seed,limit=65.,steps=16384)
            scores={}
            for tag in ("fixed","time"):
                model.load_state_dict(states[tag])
                scores[tag]=panel_stats(model,panel)
            report(path,dict(stats=stats,scores=scores,bank=stamp))
            print("done",slot,variant,k,flush=True)
            del model,stats,states
    print("end",slot,flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
