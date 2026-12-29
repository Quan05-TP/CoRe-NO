"""Three stages. Plain hashes must be supplied from the signed-off release."""
from pathlib import Path
import sys
import numpy as np
from . import horizon_stats as hs,horizon_reduce as hr,horizon_report as report
from .frontier_forecast import DESIGN
from .frontier_data import UNITS,COUNTS,PANELS
from .frontier_train import TRAINED
from .frontier_policy import POLICY,ORDERS
from .horizon_orders import rule_names

PICKS=(POLICY[0],"Even")
CHOICES=ORDERS+rule_names()
POLICIES=CHOICES+hr.EXTRA
FAMILIES={"Acoustic":(0,1,2),"Transport":(3,),"Convection":(4,)}
CONTRAST={"Macro":np.asarray([1.,1.,1.,3.,3.])/9.}
PRNG=9851393


def compare(which):
    names,groups=hs.comparison(which,POLICIES,POLICY,DESIGN.readers,TRAINED)
    if which!="decision":
        groups["Previous"]=TRAINED[8:]
        groups["OldWithAnalytic"]=DESIGN.readers[8:]
    return names,groups


def launch(mode,slot,root,split,lock,seal):
    from . import archive as ar
    assert ar.stamp(root/"split54a"/"manifest.json")==split
    assert ar.stamp(root/"orders54a"/"locked.json")==lock
    assert ar.stamp(root/"fore54a"/"sealed.json")==seal
    if mode=="reduce":
        hr.run(root/"reduce54a",slot,root/"fore54a",root/"orders54a",root/"answer54a",root/"split54a",
            study=DESIGN,counts=COUNTS,units=UNITS,seal=seal,lock=lock,split=split)
    elif mode=="stats":
        hs.run(root/"risk54a",slot,root/"reduce54a",root/"split54a",seal=seal,split=split,
               compare=compare,panels=PANELS,families=FAMILIES,contrast=CONTRAST,seed=PRNG,
               modes=("file",),units=UNITS,policies=POLICIES)
    elif mode=="report":
        report.run(root,root/"brief54a",tag="54a",seal=seal,split=split,lock=lock,seed=PRNG,
                   methods=DESIGN.readers,picks=PICKS,policies=POLICIES,panels=PANELS,
                   families=FAMILIES,expected=8*(len(TRAINED)+2*len(POLICY)),include_dev=False)
    else:raise ValueError(mode)


if __name__=="__main__":launch(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),*sys.argv[4:])
