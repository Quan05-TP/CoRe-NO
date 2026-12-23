"""Evaluate on published validation episodes. Never consult either blind test."""
from pathlib import Path
import time,sys,gc,json
import numpy as np,torch
from ..h15 import fit,mechanism
from ..h15.source import norm,rms
from ..h15.ranges import write
from . import matrix as B,stock,registered
from ..h17 import archive

@torch.no_grad()
def score(m,x,y):
    z,s=norm(x)
    p=fit.evaluate(m,z)*s
    v=mechanism.signed_metrics(p.cpu().numpy()[None],y.cpu().numpy())
    return dict(gain=float(v["gain"]),rmse=float(v["rmse"]))

def run(root,old,slot):
    src=registered.open_training(root)
    if B.sha((root/"development"/"validation.json").read_bytes())!=B.DEV_PIN:raise ValueError("development set")
    dest=root/"mechanism"
    dest.mkdir(parents=True,exist_ok=True)
    layout=B.PLANS[slot%2]
    data=stock.load(root,old,layout,"both")
    episodes=archive.load(root,layout)
    seed=18931+slot//2
    for arm in B.DEV:
        path=dest/(B.key("both",layout,seed,arm)+".json")
        if path.exists():
            if json.loads(path.read_bytes())["supply"]!=src:raise ValueError("source changed")
            continue
        model,weights,fixed,row=registered.optim(layout,arm,data,seed,B.DEV_CAP,"both")
        values={k:score(model,*v)for k,v in episodes.items()}
        row.update(slot=slot,values=values,supply=src,dev_pin=B.DEV_PIN)
        write(path,row)
        print(layout,arm,row["steps"],row["chosen"],round(row["dev"],6),
              [round(values[k]["gain"],4)for k in archive.SIZES],flush=True)
        del model,fixed,weights
        gc.collect()
    print("DEVELOPMENT COMPLETE",slot,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
