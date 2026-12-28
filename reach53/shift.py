"""Paired development study of augmentation vs architecture before any test."""
import torch, sys, time, random, json
from pathlib import Path
from .pilot import pilot, build, validation
from .source import bank, draw, SEEDS
from .fields import physical
from .small import score, examples, old_state


def run(dest, slot, folder, prev):
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    seed=SEEDS[slot]-20000
    panel=examples(folder)
    for _ in range(780):
        log=(prev/f"lane{slot}.log").read_text()
        if "end "+str(slot) in log or 'Traceback (' in log:break
        time.sleep(2)
    else:raise TimeoutError(slot)
    val=validation("cuda")
    agenda=["Bridge", "EnergyOnly", "SingleHead", "NoProbe", "Lift", "NoModes", "EnergyBridge"]
    random.Random(1003+slot).shuffle(agenda)
    pairs=[("base",draw),("shift",physical)][::1 if slot%2 else -1]
    for tag, sampler in pairs:
        out=dest/tag
        out.mkdir(exist_ok=True)
        pool=torch.cat([bank(i,64,4096,"cuda",stage=4,sampler=sampler)for i in range(4)])
        for k in agenda:
            p=out/f"{k}_{seed}.pt"
            stats=out/f"old{k}_{seed}.json"
            if stats.exists():continue
            print("begin",slot,tag,k,flush=True)
            if not p.exists():
                pilot([k],out,steps=24576,seed=seed,graph=True,batch=192,source=pool,validation_set=val)
            model=build(k).cuda()
            model.load_state_dict(old_state(p,"cuda"))
            result=score(model,panel)
            stats.write_text(json.dumps(result,allow_nan=False))
            del model
            print("done",tag,k,flush=True)
        del pool
    print("end",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
