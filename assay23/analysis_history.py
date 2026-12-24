"""Summarize all six CPU development series. No access to a held response."""
from pathlib import Path
import json
import csv
import numpy as np

BASE=Path(__file__).resolve().parent
TAGS=("dual","origin","target","predict","stair","judge")
PANELS=("Wave-Layer","Wave-Gauss","pressure","maze","ocean","heating")
MECH=(PANELS[0],PANELS[1],PANELS[-1])


def records():
    for family in TAGS:
        for mode,tag in zip(("Twelve","Thermal1Now"),("long","short")):
            f=family+"23"+tag+("A"if tag=="short"and family=="dual"else "")+".json"
            r=json.loads((BASE/f).read_bytes())
            names=set()
            for q in r:
                arm=q["method"]
                if q["seed"]!=929419 or arm in names or q["mode"]!=mode:raise ValueError(f)
                if q["spec"]!=[2304,128,112,24,3]:raise ValueError(q["spec"])
                names.add(arm)
                for part in ("terminal","selected"):
                    h=q[part]
                    out=dict(series=family,mode=mode,arm=arm,selection=part,step=2304
                         if part=="terminal"else q["choice"],params=q["params"],file=f)
                    out.update({k:h["score"][k]for k in PANELS})
                    for k in MECH:
                        g=h["profile"][k]
                        p=g["phase"]
                        axis=p["all"]
                        t=p["texture"]
                        out.update({k+"_signed":100.*axis["single"][4][3],
                             k+"_pair":100.*axis["pair"][3][3],
                             k+"_texture_phase":100.*t["single"][4][3],
                             k+"_mean_difference4":p["nest"][3]["gain"],
                             k+"_detail":g["add_detail"],k+"_sign":g["add_sign"]})
                    yield out


def main(dest):
    rows=list(records())
    if len(rows)!=156:raise ValueError(len(rows))
    with dest.open("x",newline="",encoding="utf8")as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("Twelve","Thermal1Now"):
        status={r["arm"]:r for r in rows if r["mode"]==mode and r["selection"]=="terminal"}
        print(mode)
        for k in ("Parent","DualFrame","Origin","Measured","Witness","Extend","Rewire","BreakChain",
                 "FixedPath","InvertPath","ResolvePath"):
            v=status[k]
            keys=[*PANELS,*[p+suffix for p in MECH for suffix in ("_signed","_pair")]]
            print(k,*[f"{v[p]:.2f}"for p in keys])
        for name in ("Naked","Plain"):
            np.testing.assert_allclose([status[name][k]for k in PANELS],[status["Parent"][k]for k in PANELS],
                                       atol=.01,rtol=.001)


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
