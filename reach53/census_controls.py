"""Refit previous continuation and signed-direction methods on the common packed data."""
from pathlib import Path
import sys
from . import polar,frontier
from .shells import Shell
from .census_fit import train,loss

CANDIDATES=("Resolvent","FreeRay","Direction","PolarWide","Polar","PolarSlope","Joint","Shell")


def build(name):
    assert name in CANDIDATES
    if name in frontier.ARMS:return frontier.Ray(name)
    if name=="Shell":return Shell(name)
    return polar.build(name)


def objective(net,row,weight=.36):
    if net.name in polar.ARMS:return polar.objective(net,row,weight)
    if net.name in frontier.ARMS:
        return frontier.scored(net,row[:,:77],row[:,77:])
    return loss(net,row,weight)


if __name__=="__main__":
    train(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),CANDIDATES,build,objective,"reader55a")
