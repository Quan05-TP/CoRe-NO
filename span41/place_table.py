"""Recompute the paired tangential sensitivity summaries from both exports."""
import csv
from pathlib import Path
import numpy as np


GROUPS=("seed","Ra","width","steps")
CONTROLS=("Inner","Spread","Volume","ConditionalVolume","Pooled","Prior","Uniform")
EXTRAS=("Spectral","Original","Oracle")
HOME=Path(__file__).parent


def records(fold):
    with (HOME/("placement_"+fold+".csv")).open() as f:
        rows=list(csv.DictReader(f))
    data={}
    for a in rows:
        key=(float(a["noise"]),a["method"],tuple(int(a[k])for k in GROUPS))
        assert key not in data
        data[key]=tuple(float(a[k]) for k in ("ratio","worst","sites"))
    assert len(data)==27*13*3
    return data


def paired(fold):
    data=records(fold)
    cases=sorted({k[2]for k in data})
    assert len(cases)==27 and len({k[0]for k in cases})==3
    for field in ("All","Ra","width","steps"):
        selections={"all":cases} if field=="All" else {
            v:[k for k in cases if k[GROUPS.index(field)]==v]
            for v in sorted({k[GROUPS.index(field)]for k in cases})}
        for item,keys in selections.items():
            for sigma in sorted({k[0]for k in data}):
                def values(kind):
                    return np.asarray([data[(sigma,kind,k)]for k in keys])
                for rival in CONTROLS+EXTRAS+("Pooled4",):
                    choice="Adaptive4" if rival=="Pooled4" else "Adaptive"
                    a,b=values(choice),values(rival)
                    row=dict(fold=fold,field=field,level=item,n=len(a),sigma=sigma,
                             proposal=choice,rival=rival)
                    for j,s in enumerate(("total","worst")):
                        x,y=a[:,j],b[:,j]
                        row.update({s:float(x.mean()),s+"Rival":float(y.mean()),
                                  s+"Gain":float(100*(1-x.mean()/y.mean())),
                                  s+"Wins":int((x<y).sum()),s+"Ties":int((x==y).sum())})
                    row.update(sites=float(a[:,2].mean()),rivalSites=float(b[:,2].mean()))
                    yield row


def main():
    output=[]
    for fold in ("validation","held"):
        rows=list(paired(fold))
        output.extend(rows)
        main=[x for x in rows if x["field"]=="All"and x["sigma"]==.001 and x["rival"]in CONTROLS]
        assert len(main)==len(CONTROLS)
        print(fold,"gate",all(x["totalGain"]>0 for x in main))
        for x in rows:
            if x["sigma"]!=.001:continue
            if x["field"]=="All"or (fold=="held"and x["rival"]in ("Pooled","Prior")):
                print(x["field"],x["level"],x["rival"],x["totalWins"],*(round(x[k],5)for k in
                                    ("total","totalRival","totalGain","worst","worstRival")))
    with (HOME/"placement_pairs.csv").open("w",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(output)


if __name__=="__main__":
    main()
