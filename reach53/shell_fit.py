"""Development-only matched bank intervention. Test each method on Even."""
import sys
from pathlib import Path
import torch
from . import archive as ar
from .aperture_fit import bank as initial,CLOCKS
from .budget import configure,digest,purge,fit
from .evaluate import await_fit
from .disjoint_check import released,assess
from .disjoint_fit import prepare,loss
from .frontier_fit import balanced,source
from .frontier_train import restore
from .horizon_readers import build
from .horizon_report import mean,grouped,table
from .medium_source import bank
from .schedule import snapshot,validate_record
from .shells import Shell,MOMENTS
from .span_score import rows


SEEDS=(851137,851147,851149,851159,851171,851177,851189,851191)
LR=.00054
LIMIT=50.
STEPS=12288
REF=("FullSlope","PlainHead","SignedBranch","SelfScale","Chord","DeepONet","Neighbor","SignedMLP")
ARMS=REF+MOMENTS


def training(root,stage):
    assert stage in (0,1)
    # The original mixed source. Stage 1 is independent of every first fit.
    return torch.cat([initial(root/"aperture53a"/"source",stage),
                      source(root/"forge53a",stage),bank(root/"medium55a",stage)])


def method(name):return Shell(name)if name in MOMENTS else build(name)


def run(home,slot,root,arms=ARMS,build_model=method,criterion=loss,prior=None):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    for i in range(8):await_fit(root/"medium55a"/f"lane{i}.log",i,timeout=13000)
    if prior:await_fit(root/prior/f"lane{slot}.log",slot,timeout=18000)
    torch.cuda.set_per_process_memory_fraction(.57)
    data=prepare(training(root,0),SEEDS[slot])
    dev=released(root)
    stamp=digest(data)
    draw=None
    fit(arms[0],data,20871,limit=10.,steps=128,factory=build_model,loss_fn=criterion)
    jobs=balanced(arms,slot)
    for name in jobs:
        path=home/f"{name}_{slot}.json"
        purge()
        if not path.exists():
            net,stats,states=fit(name,data,SEEDS[slot],lr=LR,batch=128,limit=LIMIT,steps=STEPS,
                                 factory=build_model,loss_fn=criterion)
            ar.put(path,dict(stats=stats,slot=slot,seed=SEEDS[slot],source=stamp,
                             file=snapshot(path.with_suffix(".pt"),states)))
            del net,states
        proof=ar.get(path)
        validate_record(proof,name,SEEDS[slot],LR,LIMIT,STEPS)
        assert ar.stamp(path.with_suffix(".pt"))==proof["file"]and proof["source"]==stamp
        if draw is None:draw=proof["stats"]["draw"]
        assert proof["stats"]["draw"]==draw
        result=[]
        for tick in CLOCKS:
            net=restore(build_model(name),path,tick)
            result.extend(dict(slot=slot,clock=tick,lead=name,**r)for r in assess(dev,net,{}))
            del net
        fn=path.with_suffix(".csv")
        rows(fn,result)
        ar.put(home/f"score_{name}_{slot}.json",dict(sha=ar.stamp(fn),receipt=ar.stamp(path)))
        print("tested",name,slot,proof["stats"]["used"],flush=True)
    print("end",slot,flush=True)


def collect(home,arms=ARMS):
    data=[]
    paths=[]
    for i in range(8):
        await_fit(home/f"lane{i}.log",i,timeout=18000)
        for name in arms:
            tag=f"{name}_{i}"
            k=ar.get(home/("score_"+tag+".json"))
            data.extend(table(home,tag,k["sha"]))
            f=home/(tag+".json")
            assert k["receipt"]==ar.stamp(f)
            s=ar.get(f)["stats"]
            paths.append(dict(name=name,slot=i,parameters=s["parameters"],updates=s["used"]["time"][0],
                              seconds=s["used"]["fixed"][1],draw=s["draw"],receipt=k["receipt"]))
    scores=[]
    for label,items in grouped(data,("clock","lead","panel","gap")):
        assert len(items)==8 and {int(a["slot"])for a in items}==set(range(8))
        scores.append(dict(**label,**mean(items,("spatial","full","slope","cosine","empty"))))
    rows(home/"paths.csv",paths)
    rows(home/"scores.csv",scores)
    ar.put(home/"summary.json",dict(sha=ar.stamp(home/"scores.csv"),paths=ar.stamp(home/"paths.csv"),
                                     purpose="development"))
    print("complete",len(scores),flush=True)


if __name__=="__main__":
    a,b,c=sys.argv[1:]
    if b=="collect":collect(Path(a))
    else:run(Path(a),int(b),Path(c))
