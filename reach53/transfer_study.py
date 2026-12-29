"""Frozen transfer. All reader and selector parameters are identical to Origin."""
from pathlib import Path
import sys
import numpy as np
from . import archive as ar
from . import horizon_stats as hs,horizon_reduce as hr,horizon_report as report
from . import horizon_forecast as hf,horizon_orders as ho
from .transfer_data import COUNTS,UNITS,PANELS,WINDOWS
from .census_fit import SEEDS
from .origin_train import TRAINED,reader,policies,loader,path,policy_seed,TOTAL
from .origin_policy import POLICY,ORDERS,decide

DESIGN=hf.Study(PANELS,WINDOWS,TRAINED,ORDERS,POLICY,reader)
PICKS=(POLICY[0],"Even")
CHOICES=ORDERS+ho.rule_names()
POLICIES=CHOICES+hr.EXTRA
FAMILIES={"Reaction":(0,),"Driven":(1,),"Compressible":(2,3)}
CONTRAST={"Macro":np.array([2.,2.,1.,1.])/6.,"EqualTasks":np.ones(4)/4.}
PRNG=29131271


def compare(which):
    names,groups=hs.comparison(which,POLICIES,POLICY,DESIGN.readers,TRAINED)
    if which!="decision":
        groups["PriorMethods"]=TRAINED[8:]
        groups["PriorAndAnalytic"]=DESIGN.readers[8:]
        groups["ExternalAndKernel"]=("DeepONet","Senseiver","Position","SHRED","Trace","TraceJ0","AKR",
                                       "Kriging","LawMean","Adaptive","Zero")
    else:groups["PriorDecisions"]=POLICIES[8:-1]
    return names,groups


def orders(root,slot,split):
    meta=root/"split58a"/"manifest.json"
    assert ar.stamp(meta)==split and ar.get(meta)["eligible"]
    pilot=root/"pilot58a"
    assert ar.stamp(pilot/"pilot.json")==ar.get(meta)["pilot"]
    folder=root/"orders58a"
    fits=root/"value57a"
    if slot=="lock":
        ho.lock(folder,pilot,root,fits,panels=PANELS,windows=WINDOWS,readers=TRAINED,
                seeds=SEEDS,actions=ORDERS,methods=POLICY,loader=loader,
                seed_for=policy_seed,nrows=TOTAL,path_for=path)
        return frozen(root,folder)
    return ho.run(folder,int(slot),pilot,fits,PANELS,WINDOWS,decide,policies,ORDERS,POLICY)


def frozen(root,folder):
    prev=root/"orders57a"
    old=ar.get(prev/"locked.json")
    new=ar.get(folder/"locked.json")
    for a in ("orders","policies","variance","readers","training","source"):
        assert old[a]==new[a]
    assert ar.stamp(folder/"costs.csv")==ar.stamp(prev/"costs.csv")==old["training"]
    assert len(old["runs"])==len(new["runs"])==8
    for x,y in zip(old["runs"],new["runs"]):
        for a in ("slot","reader","actions"):
            assert x[a]==y[a]
        for tick in ("fixed","time"):
            for a in ("policies","source"):
                assert x["stage"][tick][a]==y["stage"][tick][a]
    print("identical training and models",old["training"],flush=True)


def predict(root,op,slot,split,lock):
    meta=root/"split58a"/"manifest.json"
    assert ar.stamp(meta)==split and ar.get(meta)["eligible"]
    frozen(root,root/"orders58a")
    dest=root/"fore58a"
    args=(root/"orders58a",lock,root/"pilot58a",root/"extra58a")
    if op=="seal":return hf.seal(dest,*args,meta,study=DESIGN)
    if op=="reader":return hf.run(dest,slot,*args,root,study=DESIGN)
    if op=="reference":return hf.linear(dest,slot,*args,study=DESIGN)
    raise ValueError(op)


def score(root,op,slot,split,lock,seal):
    assert ar.stamp(root/"split58a"/"manifest.json")==split
    assert ar.stamp(root/"orders58a"/"locked.json")==lock
    assert ar.stamp(root/"fore58a"/"sealed.json")==seal
    frozen(root,root/"orders58a")
    if op=="reduce":
        hr.run(root/"reduce58a",slot,root/"fore58a",root/"orders58a",root/"answer58a",root/"split58a",
               study=DESIGN,counts=COUNTS,units=UNITS,seal=seal,lock=lock,split=split)
    elif op=="stats":
        hs.run(root/"risk58a",slot,root/"reduce58a",root/"split58a",seal=seal,split=split,compare=compare,
               panels=PANELS,families=FAMILIES,contrast=CONTRAST,seed=PRNG,modes=("file",),
               units=UNITS,policies=POLICIES)
    elif op=="report":
        report.run(root,root/"brief58a",tag="58a",seal=seal,split=split,lock=lock,seed=PRNG,
                   methods=DESIGN.readers,picks=PICKS,policies=POLICIES,panels=PANELS,
                   families=FAMILIES,expected=8*(len(TRAINED)+2*len(POLICY)),include_dev=False)
    else:raise ValueError(op)


if __name__=="__main__":
    op,slot,root=sys.argv[1:4]
    if op=="orders":orders(Path(root),slot,*sys.argv[4:])
    elif op in ("reader","reference","seal"):predict(Path(root),op,int(slot),*sys.argv[4:])
    else:score(Path(root),op,int(slot),*sys.argv[4:])
