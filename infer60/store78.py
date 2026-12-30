"""Read the independent H78 trajectory inventories by measurement role."""
from . import solve78 as sim,layout74 as l
NAMES={"field":sim.NAMES}
UNITS={p:144 for p in sim.NAMES}


def label(p,d,g):return f"{p}_d{d}_g{g}"


def plans(group):
    for p in NAMES[group]:
        for g in (14,4):yield p,1,g


def inventory(home,group,key):
    assert group=="field"
    return sim.inputs(home,1,key)["summary"]


def data(home,group,raw,p,d,g,role):
    assert group=="field"and d==1
    return sim.fetch(home,dict(n=1,summary=raw),p,g,role)
