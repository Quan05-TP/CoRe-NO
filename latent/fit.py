"""A separate process trains each slot. The student and all controls use the same clock."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from evolve import panel, clockfit, net
from . import base

CAP = 12.
EXTRA = ("Filter", "NoTrace", "NoRisk", "NoSign", "Mixer")
ARMS = net.ARMS+EXTRA


def build(arm,mask):
    if arm in net.ARMS:
        return base.Control(arm,mask)
    from .state import Filter
    return Filter(arm)


def train(public,root,slot,stage):
    torch.set_num_threads(1)
    if torch.cuda.device_count()!=1 or slot not in panel.SEEDS:
        raise ValueError("one visible card per slot")
    root.mkdir(parents=True,exist_ok=True)
    clockfit.net = SimpleNamespace(ARMS=ARMS,build=build)
    clockfit._loss = base.loss
    arms = net.ARMS if stage=="control" else EXTRA
    for task in ("Acoustic","RB","CFD"):
        x,y,vx,vy,_,_,_,pins = panel.fetch(public,task)
        arrays = [torch.as_tensor(v,device="cuda") for v in (x,y,vx,vy)]
        for j in range(len(arms)):
            arm = arms[(slot+j)%len(arms)]
            key = task+"."+arm+"."+str(slot)
            path = root/(key+".pt")
            receipt = root/(key+".json")
            files = [__file__,base.__file__,clockfit.__file__,net.__file__]
            if arm in EXTRA:
                from . import state
                files.append(state.__file__)
            inputs = {k:v for k,v in pins.items() if ".test." not in k}
            code = {Path(f).name:panel.sha(f) for f in files}
            if receipt.exists():
                old = json.loads(receipt.read_bytes())
                if old["code"]!=code or old["inputs"]!=inputs or old["sha256"]!=panel.sha(path):
                    raise ValueError(key)
                continue
            print("start",key,flush=True)
            model,h,meta = clockfit.fit(arm,*arrays,panel.MASK,slot,cap=CAP)
            meta.update(inputs=inputs, code=code, task=task, validation=h,
                        params=sum(p.numel() for p in model.parameters()))
            with path.open("xb") as f:
                torch.save(model.state_dict(),f)
            meta["sha256"] = panel.sha(path)
            with receipt.open("x") as f:
                json.dump(meta,f)
            print("done",key,meta["steps"],meta["best_rmse"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("public",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("slot",type=int)
    p.add_argument("stage",choices=("control","state"))
    train(**vars(p.parse_args()))
