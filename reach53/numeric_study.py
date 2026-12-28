"""Development comparison of numerical and analytic source distributions."""
import json
import time
import sys
import io
import random
import math
import torch
import traceback
from pathlib import Path
from .simulation import generate
from .budget import configure, purge, fit, write_once, digest, report
from .adapt import mixed
from .small import examples, score
from .source import SEEDS

ARMS = ("SingleHead","EnergyOnly","NoModes","NoShrink","DeepHead","Flow","NoCorrelation")


def draw_source(root,slot,stage,blocks=16,count=128,device="cuda"):
    dest=root/f"sim{stage}_{slot}.pt"
    meta=dest.with_suffix(".json")
    if not meta.exists():
        started=time.monotonic()
        data=generate(slot,stage,blocks,count,device)
        stamp=digest(data)
        buf=io.BytesIO()
        torch.save(data.cpu(),buf)
        write_once(dest,buf.getvalue())
        report(meta,dict(sha=stamp,seconds=time.monotonic()-started,size=len(data)))
    data=torch.load(dest,map_location="cpu",weights_only=True)
    assert data.shape==(blocks*count*128,125) and digest(data)==json.loads(meta.read_bytes())["sha"]
    return data.to(device)


def trial(dest,slot,old,prev):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    panel=examples(old)
    for _ in range(1800):
        text=(prev/f"lane{slot}.log").read_text()
        if "end "+str(slot) in text or "Traceback (" in text:break
        time.sleep(2.)
    else:raise TimeoutError(slot)
    seed=SEEDS[slot]-40000
    print("generate",slot,flush=True)
    # Two equal training priors, joined by a third 50/50 treatment.
    # Each seed uses two *different*, independently simulated shards.
    a=draw_source(dest,slot,1)
    b=draw_source(dest,slot,2)
    c=mixed("Base",stage=9,n=512)
    variants={"Analytic":c,"Simulated":torch.cat([a,b]),"Combined":torch.cat([a,c[:len(a)]])}
    grid=list(variants)
    grid=grid[slot%3:]+grid[:slot%3]
    for variant in grid:
        data=variants[variant]
        assert data.shape==c.shape
        check=digest(data)
        folder=dest/variant
        folder.mkdir(exist_ok=True)
        agenda=list(ARMS)
        random.Random(6500+slot).shuffle(agenda)
        for k in agenda:
            path=folder/f"{k}{slot}.json"
            if path.exists():continue
            purge()
            print("begin",slot,variant,k,flush=True)
            model,stats,states=fit(k,data,seed,limit=55.,steps=16384)
            scores={}
            for tag in ("fixed","time"):
                model.load_state_dict(states[tag])
                scores[tag]=score(model,panel)
            report(path,dict(stats=stats,scores=scores,bank=check))
            print("done",slot,variant,k,flush=True)
            del model,stats,states
    print("end",slot,flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
