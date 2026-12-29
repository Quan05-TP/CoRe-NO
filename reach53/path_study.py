"""Progressive release with one immutable survey and two forecast checkpoints."""
from pathlib import Path
import sys
import numpy as np
from . import archive as ar
from . import horizon_stats as hs,horizon_reduce as hr,horizon_report as report
from . import horizon_forecast as hf,horizon_orders as ho
from .path_data import COUNTS,UNITS,PANELS,WINDOWS
from .census_fit import SEEDS
from .path_train import TRAINED,reader,policies,loader,path,policy_seed,TOTAL
from .path_policy import POLICY,ORDERS,decide

DESIGN=hf.Study(PANELS,WINDOWS,TRAINED,ORDERS,POLICY,reader)
PICKS=(POLICY[0],"Even")
CHOICES=ORDERS+ho.rule_names()
POLICIES=CHOICES+hr.EXTRA
FAMILIES={"Acoustic":(0,),"Transport":(1,),"Convection":(2,)}
CONTRAST={"Macro":np.array([1.,1.,1.,0.])/3.,
          "PublicPrimary":np.array([1.,1.,0.,0.])/2.,
          "FourFamilies":np.ones(4)/4.}
PRNG=19058131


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
    meta=root/"split56a"/"manifest.json"
    assert ar.stamp(meta)==split and ar.get(meta)["eligible"]
    pilot=root/"pilot56a"
    assert ar.stamp(pilot/"pilot.json")==ar.get(meta)["pilot"]
    folder=root/"orders56a"
    fits=root/"value56a"
    if slot=="lock":
        return ho.lock(folder,pilot,root,fits,panels=PANELS,windows=WINDOWS,readers=TRAINED,
                       seeds=SEEDS,actions=ORDERS,methods=POLICY,loader=loader,
                       seed_for=policy_seed,nrows=TOTAL,path_for=path)
    return ho.run(folder,int(slot),pilot,fits,PANELS,WINDOWS,decide,policies,ORDERS,POLICY)


def predict(root,op,slot,split,lock):
    meta=root/"split56a"/"manifest.json"
    assert ar.stamp(meta)==split and ar.get(meta)["eligible"]
    dest=root/"fore56a"
    args=(root/"orders56a",lock,root/"pilot56a",root/"extra56a")
    if op=="seal":return hf.seal(dest,*args,meta,study=DESIGN)
    if op=="reader":return hf.run(dest,slot,*args,root,study=DESIGN)
    if op=="reference":return hf.linear(dest,slot,*args,study=DESIGN)
    raise ValueError(op)


def score(root,op,slot,split,lock,seal):
    assert ar.stamp(root/"split56a"/"manifest.json")==split
    assert ar.stamp(root/"orders56a"/"locked.json")==lock
    assert ar.stamp(root/"fore56a"/"sealed.json")==seal
    if op=="reduce":
        hr.run(root/"reduce56a",slot,root/"fore56a",root/"orders56a",root/"answer56a",root/"split56a",
               study=DESIGN,counts=COUNTS,units=UNITS,seal=seal,lock=lock,split=split)
    elif op=="stats":
        hs.run(root/"risk56a",slot,root/"reduce56a",root/"split56a",seal=seal,split=split,compare=compare,
               panels=PANELS,families=FAMILIES,contrast=CONTRAST,seed=PRNG,modes=("file",),
               units=UNITS,policies=POLICIES)
    elif op=="report":
        report.run(root,root/"brief56a",tag="56a",seal=seal,split=split,lock=lock,seed=PRNG,
                   methods=DESIGN.readers,picks=PICKS,policies=POLICIES,panels=PANELS,
                   families=FAMILIES,expected=8*(len(TRAINED)+2*len(POLICY)),include_dev=False)
    else:raise ValueError(op)


if __name__=="__main__":
    op,slot,root=sys.argv[1:4]
    if op=="orders":orders(Path(root),slot,*sys.argv[4:])
    elif op in ("reader","reference","seal"):predict(Path(root),op,int(slot),*sys.argv[4:])
    else:score(Path(root),op,int(slot),*sys.argv[4:])
