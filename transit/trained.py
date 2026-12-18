"""Re-evaluate exterior diagnostics for noninitial weights, including rejected fits.

No test targets are needed. Use only the same queries and archived weights.
"""
import json
from pathlib import Path
import sys
import torch
import numpy as np
from candidate.score import table
from . import infer


@torch.no_grad()
def run(b,out):
    torch.set_num_threads(1)
    rows=[]
    for t in infer.TASKS:
        q,mu,sd,pin=infer.read(b,t)
        fold=infer.fold_for(t)
        z=torch.from_numpy(q[:,:,infer.panel.MASK].copy())
        for p,(group,engine) in infer.GROUPS.items():
            f=engine.build("Flow",infer.panel.MASK).eval()
            for s in range(8):
                ck=b/group/f"{fold}.Flow.{s}.pt"
                meta=json.loads(ck.with_suffix(".json").read_bytes())
                if infer.panel.sha(ck)!=meta["sha256"]:
                    raise ValueError(ck)
                f.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True))
                pred,target,support,_,_,_=f.transport(z,inspect=True)
                err=(pred-target).double().square().sum((1,2)).numpy()
                power=target.double().square().sum((1,2)).numpy()
                norm=z.diff(dim=1)[:,:2].double().square().mean((1,2)).clamp_min(1.e-9).numpy()
                scale=norm*sd.reshape(64)**2
                for j in range(len(z)):
                    rows.append(dict(task=t,arm=p+"Flow",seed=s,index=j,public=pin,
                        selected=int(meta["selected_step"]>0),sq=err[j]*scale[j],energy=power[j]*scale[j],
                        confidence=float(support[j].mean()),relative_mse=err[j]/max(power[j],1.e-9)))
        print(t,flush=True)
    table(out,rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
