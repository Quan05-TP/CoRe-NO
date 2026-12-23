"""Freeze one proposal before any H17 blind prediction. No oracle at deployment."""
import sys,json
import numpy as np
from pathlib import Path
from ..h15.ranges import write
from ..h15 import pack
from . import matrix as B,archive

def selection():
    return {B.key("both",B.PLANS[i%2],17520+i//2,m):(i,B.PLANS[i%2],17520+i//2,m)
            for i in range(8)for m in B.DEV}

def evaluate(docs):
    if set(docs)!=set(selection()):raise ValueError("development inventory")
    records={}
    for arm in B.DEV:
        scores=[]
        for j in range(4):
            a,b=(docs[B.key("both",label,17520+j,arm)]for label in B.PLANS)
            def gain(d,group):return d["values"][group]["gain"]
            pressure=np.mean([gain(a,k)for k in ("pressure","legacy","maze")])
            heat=np.mean([gain(b,k)for k in ("ocean","older","heating")])
            # Prioritize the two new solvers. Checkpoint selection already
            # considered the full ten-solver validation performance.
            x=100*(1-a["checks"][min(range(len(a["checks"])),key=lambda i:a["checks"][i][2])][3][-2])
            y=100*(1-b["checks"][min(range(len(b["checks"])),key=lambda i:b["checks"][i][2])][3][-1])
            wave=.6*pressure+.4*x
            flow=.6*heat+.4*y
            score=.325*(wave+flow)+.35*min(wave,flow)
            scores.append(dict(seed=j,pressure=pressure,thermal=heat,corridor=x,cavity=y,
                               wave=wave,flow=flow,criterion=score))
        avg={k:float(np.mean([q[k]for q in scores]))for k in scores[0]if k!="seed"}
        if not np.isfinite(list(avg.values())).all():raise ValueError("criterion")
        records[arm]=dict(mean=avg,by_seed=scores)
    best=max(B.NOMINEES,key=lambda a:records[a]["mean"]["criterion"])
    return dict(records=records,primary=best,eligible=list(B.NOMINEES),validation=B.DEV_PIN)

def confirm(docs,source):
    for key,(i,name,seed,arm)in selection().items():
        d=docs[key]
        if (d["layout"],d["arm"],d["slot"],d["seed"],d["mode"])!=(name,arm,i,seed,"both"):
            raise ValueError("dev run")
        if d["cap"]!=B.DEV_CAP or d["dev_pin"]!=B.DEV_PIN or d["supply"]!=source:
            raise ValueError("development source")
        if set(d["values"])!=set(archive.SIZES):raise ValueError("development names")
        if d["chosen"]!=min(d["checks"],key=lambda a:a[2])[0]:raise ValueError("development selector")
        if d["fixed_steps"]!=B.FIXED or max(k[1]for k in d["checks"])>B.DEV_CAP:raise ValueError("cap")
    return evaluate(docs)

def choose(root):
    src=pack.get_digest(root/"supply.json")
    docs={};pins={}
    for k in selection():
        p=root/"mechanism"/(k+".json")
        docs[k]=json.loads(p.read_bytes())
        pins[k]=pack.get_digest(p)
    result=confirm(docs,src)
    result.update(input=B.PIN,supply=src,dev=pins)
    write(root/"nomination.json",result)
    print("NOMINATED",result["primary"],pack.get_digest(root/"nomination.json"),flush=True)
    for m in sorted(result["records"],key=lambda a:-result["records"][a]["mean"]["criterion"]):
        print(m,{k:round(v,4)for k,v in result["records"][m]["mean"].items()},flush=True)
if __name__=="__main__":choose(Path(sys.argv[1]))
