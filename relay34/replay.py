"""Rebuild three H34 development comparisons with synthetic and released data."""
import sys,shutil
from pathlib import Path
from threadpoolctl import threadpool_limits
from . import study,subspace,material,packets,tabulate,kernel_study

LONG=("Regress","Direct","Native","H31SymWide","Joint","H31LiftNative","Transport33","H31March")
SPACE=("Rotate","Plain","Break","Channels","Raw","Learned","Recover","Aligned","UnitFree",
       "NoPhase","JointRisk","Fitted","Context","Whitened","Narrow","NoMean","StaticMap",
       "Random","RotateWide","PlainWide")
assert set(SPACE)==set(subspace.NAMES)


def simulate(folder):
    folder.mkdir(parents=True,exist_ok=True)
    for s in ("Study","Cal","Check"):
        material.pressures(folder,s)
        packets.make(folder,s)


def run(folder,root,older,tables):
    simulate(folder)
    for cohort,arms,steps,cap in (("pilot",study.PILOT,8192,36.),("series",LONG,24576,108.),
                                 ("space",SPACE,8192,36.)):
        study.run(folder,root,older,folder/cohort,arms=arms,steps=steps,cap=cap,batch=32)
        tabulate.collect(root,folder/cohort,tables/cohort)
    kernel_study.run(folder,older)
    shutil.copyfile(folder/"kernel.csv",tables/"kernel.csv")


if __name__=="__main__":
    with threadpool_limits(1):run(*map(Path,sys.argv[1:]))
