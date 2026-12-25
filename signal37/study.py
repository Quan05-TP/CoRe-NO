"""Rebuild geometry, analytic checks, replica experiment and small fits."""
from pathlib import Path
import argparse
import numpy as np
from . import design,sites,lag,pilot,identify,replicas,optimal,increments


EXTRA=("risk25","risk24","risk23","risk26","risk30","dPilot","dRepeat","dJoint")


def rebuild(out):
    plan={}
    for name,opts in (("cover",{}),("repeat",dict(mincount=2)),
                      ("sym",dict(style="square",mincount=4)),
                      ("mass",dict(mincount=1,power=.72,flex=.3))):
        _,plan[name],_=design.batch(12,trials=188000,**opts)
    design.serial(plan,out/"designs.json")
    sites.program(out/"stations.json")
    optimal.build(out/"optimal.json")
    increments.build(out/"increments.json")
    for k in ("designs","stations","optimal","increments"):
        f=k+".json"
        assert (out/f).read_bytes()==Path(__file__).with_name(f).read_bytes()


def run(root,out,search=False,fits=False):
    out.mkdir(exist_ok=True,parents=True)
    if search:rebuild(out)
    print(identify.test(root))
    pilot.geometry(root,out/"coverage.csv")
    identify.geometry(root,out/"basis.csv")
    with replicas.threadpool_limits(1):
        replicas.stress(root,out/"analytic.csv")
        replicas.diagnostic(root,out/"replicas.csv")
    if fits:
        pilot.fit(root,out/"regress")
        pilot.fit(root,out/"regress",layouts=EXTRA)
        pilot.combine(out/"regress",out/"regress.csv",layouts=pilot.REGRESSION+EXTRA)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--search",action="store_true")
    p.add_argument("--fits",action="store_true")
    run(**vars(p.parse_args()))
