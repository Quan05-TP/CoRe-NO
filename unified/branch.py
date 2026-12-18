"""Exploratory whole-branch omission on legacy validation objects.

The destination physics features were calibrated on its own training
objects. Only the shared correction is transferred without refitting.
"""
import argparse
from pathlib import Path

import torch

from . import panels, model, study

PAIRS=(("HX","LDC"),("EL","PO"),("CY","AR"))
ARMS=("Transport","Anchor","Second","Band","Ridge","Kernel","Tether","NoGate",
      "Scalar","Shared","Residual","Direct","LogGain","Unrestricted")


def run(cache,root,slot):
    device=torch.device("cuda")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if torch.cuda.device_count()!=1:
        raise RuntimeError("one CUDA device per worker required")
    seed=study.SEEDS[slot]
    for folder in ("weights","val"):
        (root/folder).mkdir(exist_ok=True,parents=True)
    raw={t:panels.read(cache,t,"train") for t in panels.OLD}
    inp={t:panels.read(cache,t,"val") for t in panels.OLD}
    dest={}
    for t,b in inp.items():
        y=b.pop("y")
        dest[t]=(model.packet(b,device),y.shape,panels.panel(cache,t,"val"),y,b["w"])
    for pair in PAIRS:
        train=[raw[t] for t in panels.OLD if t not in pair]
        pooled=model.mixture([model.packet(p,device) for p in train])
        for arm in ARMS:
            study.outputs(root,"-".join(pair),pooled,{k:dest[k] for k in pair},
                          arm,seed,device,90.,3072,32768,train,inp)
    print("drained",slot,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--slot",choices=range(8),type=int,required=True)
    run(**vars(p.parse_args()))
