"""Seal all policy outputs before releasing any additional readings."""
import sys
from pathlib import Path
from . import horizon_orders as h
from .frontier_train import SEEDS,TRAINED,TOTAL,policy_seed,policies,verify,path
from .frontier_policy import ORDERS,POLICY,decide
from .frontier_data import PANELS,WINDOWS


def execute(folder,slot,pilot,fits):
    return h.run(folder,slot,pilot,fits,PANELS,WINDOWS,decide,policies,ORDERS,POLICY)


def load(f,name,slot,seed,is_reader):
    meta=verify(f,name,slot,is_reader)
    assert meta["stats"]["seed"]==seed
    return meta


def lock(folder,pilot,new,old,fits):
    return h.lock(folder,pilot,(new,old),fits,panels=PANELS,windows=WINDOWS,readers=TRAINED,seeds=SEEDS,
                  actions=ORDERS,methods=POLICY,loader=load,seed_for=policy_seed,nrows=TOTAL,path_for=path)


if __name__=="__main__":
    root,mode=sys.argv[1:3]
    if mode=="lock":lock(Path(root),*map(Path,sys.argv[3:]))
    else:execute(Path(root),int(mode),*map(Path,sys.argv[3:]))
