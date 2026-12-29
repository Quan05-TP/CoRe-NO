"""Compare disjoint support heads on the stronger earlier mixed-source proposals.

Uses disclosed development outcomes on the fixed Even purchase. Reuses
locked proposals and training banks. The calibration costs are additional.
"""
from pathlib import Path
import sys
import torch
from . import archive as ar
from .aperture_fit import CLOCKS,bank as original
from .budget import configure,digest,purge
from .disjoint_fit import prepare
from .disjoint_source import bank
from .disjoint_check import heads,assess,released
from .evaluate import await_fit
from .frontier_fit import source,SEEDS
from .frontier_train import reader
from .horizon_report import table,mean,grouped
from .span_score import rows

STREAMS=("Mixed","Wide")
PROPOSALS=("FullSlope","Chord","PlainHead")


def run(home,slot,root):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.53)
    seed=SEEDS[slot]
    sample=torch.cat([original(root/"aperture53a"/"source",1),source(root/"forge53a",1)])
    choices={"Mixed":prepare(sample,seed+21),"Wide":prepare(bank(root/"src55a",1),seed+21)}
    dev=released(root)
    training={}
    for tick in CLOCKS:
        for lead in PROPOSALS:
            net,m=reader((root/"rays54a",root/"reader54a"),lead,slot,tick)
            if not training:training=dict(source=m["source"],draw=m["stats"]["draw"])
            assert m["source"]==training["source"]and m["stats"]["draw"]==training["draw"]
            for which in STREAMS:
                dest=home/which
                cal=choices[which]
                models=heads(dest,slot,lead,tick,cal,net,m)
                rec=[dict(slot=slot,clock=tick,lead=lead,data=which,**r)for r in assess(dev,net,models)]
                f=home/f"{lead}_{tick}_{which}_{slot}.csv"
                if not f.exists():rows(f,rec)
                ar.put(f.with_suffix(".json"),dict(sha=ar.stamp(f),cal=digest(cal),lead=m["file"],**training))
                print("tested",tick,lead,which,slot,flush=True)
                del models
                purge()
            del net
    print("end",slot,flush=True)


def collect(home):
    from time import time,sleep
    scores=[]
    for tick in CLOCKS:
        for lead in PROPOSALS:
            for which in STREAMS:
                data=[]
                for i in range(8):
                    f=home/f"{lead}_{tick}_{which}_{i}.json"
                    end=time()+6000
                    while not f.exists():
                        assert time()<end
                        if (home/f"lane{i}.log").is_file()and "Traceback ("in (home/f"lane{i}.log").read_text():
                            raise RuntimeError(("worker failed",i))
                        sleep(2.)
                    data.extend(table(home,f.stem,ar.get(f)["sha"]))
                part=[]
                for label,items in grouped(data,("clock","lead","data","panel","gap","adjust")):
                    assert len(items)==8 and {int(d["slot"])for d in items}==set(range(8))
                    part.append(dict(**label,**mean(items,("spatial","full","slope","cosine","empty"))))
                rows(home/f"{lead}_{tick}_{which}.csv",part)
                scores.extend(part)
                print("summary",tick,lead,which,len(scores),flush=True)
    rows(home/"scores.csv",scores)
    ar.put(home/"summary.json",dict(sha=ar.stamp(home/"scores.csv"),purpose="development"))
    print("complete",len(scores),flush=True)


if __name__=="__main__":
    a,b,c=sys.argv[1:]
    if b=="collect":collect(Path(a))
    else:run(Path(a),int(b),Path(c))
