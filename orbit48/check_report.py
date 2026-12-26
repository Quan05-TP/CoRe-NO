"""Verify panel counts from the published paired scores, without raw data."""
import csv
import json
from pathlib import Path

HOME=Path(__file__).resolve().parent
NAMES=("Archive","Solar","Plate","Room","Single","Diffuse","Stages")
PANELS=("Sound","Center","Boundary","Energy","Vertical","Plate","RawRoom",
        "Single0","Single1","Diffuse0","Diffuse1","Movie1","Movie2")


def rows(root,name):
    for group in NAMES:
        with (root/group/(name+".csv")).open(encoding="utf8")as f:
            for r in csv.DictReader(f):
                assert r["archive"]==group
                if int(r["delay"])==0 and r["panel"]in PANELS:yield r


def inspect(root,pool):
    def selected(file):
        return (r for r in rows(root,file)if r["pool"]==pool)
    a={(r["panel"],r["clock"]):r for r in selected("leaders")}
    assert len(a)==2*len(PANELS)
    counts=[]
    for clock in ("time","fixed"):
        rows_=list(a[p,clock]for p in PANELS)
        for r in rows_:
            assert abs(100.*(1.-float(r["risk"])/float(r["ref"]))-float(r["gain"]))<1.e-6
            flag=bool(r["lo"]and float(r["lo"])>0. and int(r["wins"])==8 and float(r["gain"])>0.)
            assert int(r["passClock"])==flag
        counts.append(sum(float(r["gain"])>0 for r in rows_))
    wins=[p for p in PANELS if all(int(a[p,t]["passClock"])for t in ("fixed","time"))]
    assert set(wins)=={r["panel"]for r in selected("decision")if int(r["positive"])}
    return counts,wins


def verify():
    current=HOME/"report"
    prior=HOME.parent/"aperture47"/"report"
    for n in NAMES:
        a,b=[json.loads((p/n/"manifest.json").read_text())for p in (current,prior)]
        assert a["previous"]==b["digest"]
        assert all(a[k]==b[k]for k in ("target","inputs","key","sources"))
    plans=[(prior,"same",[1,3],[]),(current,"same",[8,8],["Boundary","Movie1","Movie2"]),
           (current,"strong",[5,7],["Movie1","Movie2"]),(current,"all",[0,1],[])]
    for root,pool,expected,positive in plans:
        pair,wins=inspect(root,pool)
        print(root.parent.name,pool,*pair,wins)
        assert pair==expected and wins==positive


if __name__=="__main__":verify()
