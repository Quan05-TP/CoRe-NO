"""Scale and propagation study. Existing H52 controls and virtual sources only."""
import random
import time
import json
import sys
from pathlib import Path

import torch
from .source import bank, draw, SEEDS
from .small import examples, score, old_state
from .pilot import build, pilot, validation
from .propagation import all_laws


def study(dest, slot, old, after):
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    panel=examples(old)
    for _ in range(750):
        if (after/f"lane{slot}.log").is_file():
            log=(after/f"lane{slot}.log").read_text()
            if "end "+str(slot) in log or 'Traceback (' in log:break
        time.sleep(3.)
    else:raise TimeoutError(slot)
    seed=SEEDS[slot]-20000
    todo=["Path","NoUpdate","NoEvidence","PathEnergy","SharedBand",
          "NoDelay","PathFlat","PathNoProbe","PathDirect"]
    random.Random(889100+slot).shuffle(todo)
    print("compiling",flush=True)
    all_laws(False)
    pool=torch.cat([bank(i,64,4096,"cuda",stage=4,sampler=draw)for i in range(4)])
    val=validation("cuda")
    for k in todo:
        path=dest/f"{k}_{seed}.pt"
        stats=dest/f"old{k}_{seed}.json"
        if stats.exists():continue
        print("begin",slot,k,time.time(),flush=True)
        if not path.exists():
            pilot([k],dest,steps=24576,seed=seed,graph=True,batch=192,source=pool,validation_set=val)
        model=build(k).cuda()
        model.load_state_dict(old_state(path,"cuda"))
        result=score(model,panel)
        stats.write_text(json.dumps(result,allow_nan=False))
        del model
        print("done",slot,k,time.time(),flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":
    study(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
