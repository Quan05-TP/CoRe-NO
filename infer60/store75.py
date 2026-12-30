"""Held-out numerical input reader. Seals include the accuracy checks."""
from . import solve75 as sim, layout74 as layout
NAMES={"field":sim.NAMES}
STEPS=4


def inventory(home,group,key):
    assert group=="field"
    return sim.inputs(home,STEPS,key)["summary"]


def plans(group):
    for name in NAMES[group]:
        for g in layout.GAPS:yield name,1,g


def label(p,d,g):
    assert p in sim.NAMES and d==1 and g in layout.GAPS
    return f"{p}_d{d}_g{g}"


def data(home,group,raw,p,d,g,role):
    assert p in NAMES[group]and d==1
    return sim.fetch(home,{"n":STEPS,"summary":raw},p,g,role)
