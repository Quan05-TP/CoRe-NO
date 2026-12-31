"""Development diagnostics for candidate-set correction and violations."""
from pathlib import Path
import sys,numpy as np
from .wrap120 import read,archive,table


def run(home,root):
    rows=[]
    names=[]
    for nm,n in (("base",24),("state",22),("transfer",1)):
        data=read(home/"common121a",nm,6)
        assert len(data)==len(set((d["slot"],d["panel"],d["gap"],d.get("option",""))for d in data))==192*n
        if nm!="transfer":
            for g in ("14","4"):
                for arm in sorted(set(d["option"]for d in data)):
                    group=[d for d in data if d["option"]==arm and d["gap"]==g]
                    assert len(group)==96
                    raw=np.array([float(d["error"]) for d in group])
                    v=np.array([float(d.get("final",d["error"]))for d in group])
                    assert np.isfinite(raw).all() and np.isfinite(v).all()
                    rows.append(dict(stage=nm,gap=g,arm=arm,error=raw.mean(),after=v.mean()))
        names.append(nm+".csv")
        table(root/names[-1],data)
    table(root/"macro.csv",rows)
    for row in rows:
        if row["arm"]in ("Common","Direction","NoState","Original","NoAgreement","Scalar"):
            print(row["gap"],row["arm"],round(row["error"],6),round(row["after"],6))
    archive(home,root,names+["macro.csv"],"pack121_")


if __name__=="__main__":
    job,path=sys.argv[1:]
    run(Path(path),Path(job))
