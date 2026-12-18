"""Separate H4 sensitivity study with weights that may change sign."""
import argparse
from pathlib import Path
import json
import os
import torch
from chronos import report
from evolve import panel, review, run
from . import signed, common, base, fit


def predict(public,root,models,slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for sub in ("timing","pred"):
        (root/sub).mkdir(parents=True,exist_ok=True)
    fields = [signed.__file__,base.__file__,fit.__file__,fit.clockfit.__file__]
    for t in panel.TASKS:
        *_,q,mu,sd,pins = panel.fetch(public,t)
        for a in signed.NAMES:
            k = f"{t}.{a}.{slot}"
            path = models/(k+".pt")
            meta = json.loads((models/(k+".json")).read_bytes())
            if not (panel.sha(path)==meta["sha256"] and meta["inputs"]==
                    {n:v for n,v in pins.items() if ".test." not in n}
                    and meta["code"]=={Path(f).name:panel.sha(f) for f in fields}
                    and meta["batch"]==64 and meta["seconds"]<=12 and len(meta["checks"])==8):
                raise ValueError(k)
            m = signed.build(a,panel.MASK)
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            with torch.no_grad():
                y = m.cuda().eval()(torch.as_tensor(q,device="cuda")).cpu().numpy()
            meta.update(inputs=pins,budget="explore")
            run.write(root,t,a,slot,y*sd+mu,meta)
    print("predicted",slot,flush=True)


def evaluate(raw,root,original):
    old = json.loads((original/"seal.json").read_bytes())
    previous = json.loads((original/"scored.json").read_bytes())
    if previous["seal"]!=panel.sha(original/"seal.json") or old["sources"]!=review._sources(raw,old["counts"]):
        raise ValueError("different panel")
    compute = []
    for t in panel.TASKS:
        for a in old["arms"]+list(signed.NAMES):
            for i in panel.SEEDS:
                key = f"{t}.{a}.{i}"
                if a in signed.NAMES:
                    r = json.loads((root/"timing"/(key+".json")).read_bytes())
                    compute.append({k:r[k] for k in ("task","arm","seed","steps","seconds","best_step","sha256")})
                else:
                    for name in ("timing/"+key+".json","pred/"+key+".npz"):
                        if not (root/name).exists():
                            os.link(original/name,root/name)
                    if panel.sha(root/"pred"/(key+".npz"))!=old["predictions"][key+".npz"]:
                        raise ValueError(key)
    arms = old["arms"]+list(signed.NAMES)
    sig = review.freeze(raw,root,panel.TASKS,arms)
    print(sig,flush=True)
    s,_,g,v = review._score(raw,root,panel.TASKS,arms,panel.SEEDS,sig)
    comparisons = {"matched":list(common.CONTROLS),"initial":["Trace"],
                   "reference":old["arms"],"previous":["Observer"],
                   "positive":["Positive"],"no_alignment":["NoAlignment"]}
    rows = review._rows(s,g,v,{"Signed":comparisons},10000)["Signed"]
    for n,items in (("signed.csv",rows),("signed_compute.csv",compute)):
        if not (root/n).exists():
            report._csv(root/n,items)
    print("checked",len(compute),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("predict","evaluate"))
    p.add_argument("paths",type=Path,nargs=3)
    p.add_argument("--slot",type=int)
    a=p.parse_args()
    if a.stage=="predict":
        predict(*a.paths,a.slot)
    else:
        evaluate(*a.paths)
