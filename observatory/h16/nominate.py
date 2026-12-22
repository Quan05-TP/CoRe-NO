"""Choose one propagation model mechanically, before any held prediction."""
import json,sys
import numpy as np
from pathlib import Path
from . import blind_protocol as B,development
from observatory.h15.ranges import write,sha
from observatory.h15 import pack

def evaluate(documents):
    # External tests are not available. Development pressure uses the
    # multitime geometry. Flow uses near-wall readings. Average the three
    # flow datasets internally before giving each physical system half.
    records={}
    for arch in development.DEV:
        scores=[]
        for i in range(4):
            a,b=(documents[B.key("both",label,958+i,arch)]for label in B.PLANS)
            def gain(d,k):return d["values"][k]["gain"]
            flow=np.mean([gain(b,k)for k in ("oldRB","oldDev","HeatingDev")])
            pressure=gain(a,"oldAcoustic")
            validation=(a["dev"]+b["dev"])*.5
            # 3/4 of the criterion comes from prospective external transfer.
            # 1/4 from equal-solver validation in the simulated training family.
            value=.375*(pressure+flow)+25.*(1.-validation)
            scores.append(dict(seed=958+i,pressure=pressure,thermal=flow,oldRB=gain(b,"oldRB"),
                oldDev=gain(b,"oldDev"),heating=gain(b,"HeatingDev"),
                validation=validation,criterion=value))
        mean={k:float(np.mean([v[k]for v in scores]))for k in scores[0]if k!="seed"}
        if not np.isfinite(list(mean.values())).all():raise ValueError("invalid score")
        records[arch]=dict(mean=mean,by_seed=scores)
    best=max(B.NOMINEES,key=lambda a:records[a]["mean"]["criterion"])
    return dict(records=records,primary=best,eligible=list(B.NOMINEES))

def choose(root):
    data={}
    pins={}
    for arm in development.DEV:
        for slot in range(8):
            name=B.PLANS[slot%2]
            seed=958+slot//2
            key=B.key("both",name,seed,arm)
            f=root/"mechanism"/(key+".json")
            raw=f.read_bytes()
            pins[key]=sha(raw)
            row=json.loads(raw)
            if (row["arm"],row["layout"],row["slot"],row["seed"],row["mode"])!=(arm,name,slot,seed,"both"):
                raise ValueError("development identity")
            if row["cap"]!=60. or row["fixed_steps"]!=B.FIXED:raise ValueError("budget")
            data[key]=row
    result=evaluate(data)
    result.update(dev=pins,input=B.PIN,supply=pack.get_digest(root/"supply.json"))
    write(root/"nomination.json",result)
    print("NOMINATED",result["primary"],pack.get_digest(root/"nomination.json"),flush=True)
    for name in sorted(result["records"],key=lambda n:-result["records"][n]["mean"]["criterion"]):
        r=result["records"][name]["mean"]
        print(name,*[round(r[t],4)for t in ("criterion","pressure","thermal","heating","oldRB","oldDev","validation")])

if __name__=="__main__":choose(Path(sys.argv[1]))
