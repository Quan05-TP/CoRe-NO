"""Reproduce the exploratory velocity and instrument studies on CUDA."""
from pathlib import Path
import sys
import numpy as np
from . import challenge_pairs as H, replay_pairs as R
from . import sensor_pairs as S, velocity_pairs as V


def reproduce(root):
    source=root/"noslip"
    source.mkdir(exist_ok=True,parents=True)
    for j in range(8):
        factor=j//4
        dest=source/f"pairs{j}.npz"
        if not dest.exists():
            V.run(dest,3188500+47*j,side=(24,32)[factor],h=(16,20)[factor],
                  warm=(800,1200,600,1600)[j%4])
        R.main(source,j,(1,2,4)if j==0 else (1,2))
    layout=Path(__file__).with_name("development")/"layout_pairs.json"
    got=S.choose(S.cases(source,range(4)))
    frozen=S.designs(layout)
    assert set(got)==set(frozen)
    if not all(np.array_equal(got[k],frozen[k])for k in got):
        print("Numerical design mismatch. Evaluating the frozen list.")
    rows=S.report(source,layout,root/"views.csv")
    assert len(rows)==2100
    H.run(root/"challenge",layout,root/"challenge.csv")
    challenge=list(H.diagnostics(root/"challenge"))
    assert len(challenge)==2400
    own=[r for r in challenge if r["constructed"]==r["measured"]]
    assert len(own)==240
    for label,table in (("initial",rows),("renewed",own)):
        if table is rows:
            table=[r for r in table if r["design"]=="fixed"and r["refine"]==2]
        good=[r for r in table if r.get("peak",r.get("max"))<=.001]
        print(label,len(good),len(table),flush=True)


if __name__=="__main__":reproduce(Path(sys.argv[1]))
