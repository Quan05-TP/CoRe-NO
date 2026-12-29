"""Fit independent gain estimators on the expanded-prior readers."""
from pathlib import Path
import sys
import torch
from . import archive as ar
from .aperture_fit import CLOCKS
from .budget import configure,purge,digest
from .disjoint_check import heads,assess,released
from .disjoint_fit import prepare
from .disjoint_source import bank as wide
from .evaluate import await_fit
from .frontier_train import restore
from .horizon_report import table,mean,grouped
from .medium_source import bank
from .schedule import validate_record
from .shell_fit import SEEDS,LR,LIMIT,STEPS,method
from .span_score import rows


PROPOSALS=("SignedMLP","SelfScale","Neighbor","Shell")


def load(root,slot,tick,name):
    f=root/"shell55a"/f"{name}_{slot}.json"
    m=ar.get(f)
    assert m["slot"]==slot and m["file"]==ar.stamp(f.with_suffix(".pt"))
    validate_record(m,name,SEEDS[slot],LR,LIMIT,STEPS)
    return restore(method(name),f,tick),m


def sample(root,slot):
    x=torch.cat([wide(root/"src55a",1),bank(root/"medium55a",1)])
    return prepare(x,SEEDS[slot]+21)


def run(home,slot,root):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(root/"choice55a"/f"lane{slot}.log",slot,timeout=4700)
    torch.cuda.set_per_process_memory_fraction(.59)
    cal=sample(root,slot)
    dev=released(root)
    for tick in CLOCKS:
        for name in PROPOSALS:
            net,m=load(root,slot,tick,name)
            h=heads(home,slot,name,tick,cal,net,m,warmup=None)
            r=[dict(slot=slot,clock=tick,lead=name,data="Combined",**j)for j in assess(dev,net,h)]
            f=home/f"{name}_{tick}_{slot}.csv"
            rows(f,r)
            ar.put(f.with_suffix(".json"),dict(sha=ar.stamp(f),lead=m["file"],source=m["source"],cal=digest(cal)))
            print("tested",tick,name,slot,flush=True)
            del net,h
            purge()
    print("end",slot,flush=True)


def collect(home):
    data=[]
    for i in range(8):
        await_fit(home/f"lane{i}.log",i,timeout=12400)
        for name in PROPOSALS:
            for tick in CLOCKS:
                f=home/f"{name}_{tick}_{i}.json"
                data.extend(table(home,f.stem,ar.get(f)["sha"]))
    result=[]
    for label,items in grouped(data,("clock","lead","data","panel","gap","adjust")):
        assert len(items)==8 and {int(d["slot"])for d in items}==set(range(8))
        result.append(dict(**label,**mean(items,("spatial","full","slope","cosine","empty"))))
    rows(home/"scores.csv",result)
    ar.put(home/"summary.json",dict(sha=ar.stamp(home/"scores.csv"),purpose="development"))
    print("complete",len(result),flush=True)


if __name__=="__main__":
    a,b,c=sys.argv[1:]
    if b=="collect":collect(Path(a))
    else:run(Path(a),int(b),Path(c))
