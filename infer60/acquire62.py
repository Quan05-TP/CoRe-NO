"""Counterfactual policy training with shared observations and paired budgets."""
from pathlib import Path
import sys
from . import train_policy as reference
from .train_policy import record,seed,labels,SECONDS,STEPS,values
from .ambiguity_policy import CANDIDATES,PRIMARY,NEW,factory,objective
from .train62 import load,verify
from .atlas62 import PRIMARY as READER
from .registry import TICKS,ar,SLOTS
from reach53.frontier_train import restore
import torch

ACQ="purchase62a"


def setup(home,slot):
    # All trained policies see the same source-world outcomes for Witness.
    # The already-fitted policies used on Resolve remain frozen controls.
    reference.METHODS=CANDIDATES
    reference.PRIMARY=READER
    reference.MAIN=PRIMARY
    reference.model=factory
    reference.objective=objective
    reference.load=load
    entry=verify(home,slot,READER)
    return entry


def collection(home,slot,tick):
    root=home/ACQ/tick/str(slot)
    doc=ar.get(root/"source.json")
    assert doc["reader"]==verify(home,slot,READER)["file"]
    assert doc["clock"]==tick and doc["rows"]==2076672
    data={}
    for k in CANDIDATES:
        item,p=record(root,slot,k)
        assert item["trial"]==doc["trial"]
        data[k]=item,p
    assert len({v[0]["stats"]["draw"]for v in data.values()})==1
    return doc,data


def get(home,slot,tick,device="cuda"):
    doc,ledger=collection(home,slot,tick)
    models={k:restore(factory(k),p,tick,device)for k,(v,p)in ledger.items()}
    return models,torch.tensor(doc["source_rule"],device=device).long()


def run(home,job,slot):
    assert job==home/ACQ
    setup(home,slot)
    reference.run(home,job,slot,home)
    for t in TICKS:collection(home,slot,t)
    print("verified",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[3]),Path(sys.argv[1]),int(sys.argv[2]))
