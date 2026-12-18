"""Supplementary common 72-law prior, eight seeds and both weight choices."""
import sys
from pathlib import Path
import json

import torch
import numpy as np
from . import query,posterior
from evolve import panel


@torch.no_grad()
def evaluate(base, slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if slot not in panel.SEEDS or torch.cuda.device_count()!=1:
        raise ValueError(slot)
    for fold in panel.TASKS:
        tasks = (fold,"Gray","Active") if fold=="RB" else (fold,)
        rows = {t:{} for t in tasks}
        loads = {t:query.read(base/"public",t) for t in tasks}
        x=torch.as_tensor(np.concatenate([loads[t][0] for t in tasks]),device="cuda")
        *_,pins=panel.fetch(base/"public",fold)
        source={k:v for k,v in pins.items() if ".test." not in k}
        source["pairs.npz"]=panel.sha(base/"pairs.npz")
        ledger={}
        for arm in posterior.ARMS:
            key=f"{fold}.{arm}.{slot}"
            name="Post"+arm
            f=base/"post"/(key+".pt")
            m=json.loads(f.with_suffix(".json").read_bytes())
            if (panel.sha(f)!=m["sha256"] or m["inputs"]!=source or
                (m["arm"],m["seed"],m["task"])!=(arm,slot,fold) or "A800" not in m["device"]
                or not 0<m["seconds"]<=m["cap_seconds"]==12 or len(m["checks"])!=8 or m["batch"]!=64):
                raise ValueError(key)
            ledger[name]={k:m[k] for k in ("arm","seed","steps","best_step","sha256","seconds",
                "attempted_seconds","params","selected_step")}
            ledger[name].update(wall=m["wall_with_zero"],zero=m["validation"][0],updated=m["best_updated_joint"])
            model=posterior.build(arm,panel.MASK)
            model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            updated=model.cuda().eval()(x).cpu().numpy().astype(float)
            torch.manual_seed(slot)
            initial=posterior.build(arm,panel.MASK).cuda().eval()(x).cpu().numpy().astype(float)
            i=0
            for t in tasks:
                _,mu,sd,_=loads[t]
                s=slice(i,i+len(mu))
                rows[t][name]=(updated if m["selected_step"] else initial)[s]*sd+mu
                rows[t][name+"Updated"]=updated[s]*sd+mu
                i+=len(mu)
        for t in tasks:
            query.save(base/"postpred",t,slot,rows[t],dict(pin=loads[t][-1],fold=fold,
                       weights=ledger,postquery=panel.sha(__file__)))
            print("predicted",t,slot,flush=True)
    print("complete",slot,flush=True)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),int(sys.argv[2]))
