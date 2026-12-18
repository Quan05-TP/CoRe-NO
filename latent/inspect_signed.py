"""Extra motion diagnostics for frozen Signed and its ablations, after scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

from chronos import report
from evolve import panel, review
from . import signed, diagnostics


def inspect(raw,root,public):
    seal = json.loads((root/"seal.json").read_bytes())
    receipt = json.loads((root/"scored.json").read_bytes())
    if receipt["seal"]!=panel.sha(root/"seal.json"):
        raise ValueError("seal changed")
    targets = review._targets(raw,seal)
    arms = signed.NAMES + ("Trace","Observer","Spectrum","Transport","SameFNO","SameConvGRU")
    motion = []
    gates = []
    for task in panel.TASKS:
        y,ids = targets[task]
        *_,q,_,_,_ = panel.fetch(public,task)
        z = q[:,:,panel.MASK].astype(float)
        z -= z.mean((1,2),keepdims=True)
        contrast = (np.diff(z,axis=1)**2).mean((1,2))/((z*z).mean((1,2))+1.e-12)
        gate = (1.-(contrast-.25)/.60).clip(0,1)
        gates.append(dict(task=task,n=len(gate),inactive=int((gate==0).sum()),
                          full=int((gate==1).sum()),mean=gate.mean()))
        forecasts = []
        for arm in arms:
            seq = []
            for i in panel.SEEDS:
                name = f"{task}.{arm}.{i}.npz"
                path = root/"pred"/name
                if seal["predictions"][name]!=panel.sha(path):
                    raise ValueError(name)
                with np.load(path) as f:
                    seq.append(f["pred"].astype(float))
            forecasts.append(np.stack(seq))
        rows,_ = diagnostics.compare(task,ids,arms,y,forecasts,10000)
        motion.extend(rows)
    for n,items in (("signed_motion.csv",motion),("signed_gate.csv",gates)):
        if not (root/n).exists():
            report._csv(root/n,items)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("raw","root","public"):
        p.add_argument(name,type=Path)
    inspect(**vars(p.parse_args()))
