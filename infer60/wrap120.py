"""Score blocked current extrapolation and verify the common H53 source features."""
from .registry import ar,table
from .report69 import archive
from pathlib import Path
import csv,sys,numpy as np


def read(root,key,n):
    return [d for i in range(n)for d in csv.DictReader(open(root/(key+str(i)+".csv")))]


def collect(home,root):
    rows=read(home/"challenge120a","score",6)
    evidence=read(home/"challenge120a","check",6)
    prior=read(home/"prior119a","score",8)
    audit=read(home/"audit119a","check",8)
    assert len(rows)==480 and len(evidence)==48 and len(prior)==192 and len(audit)==1440
    assert len(set((v["arm"],v["panel"],v["gap"])for v in rows))==480
    assert len(set((v["slot"],v["panel"],v["gap"])for v in prior))==192
    assert len(set((v["slot"],v["role"],v["group"])for v in audit))==1440
    assert max(float(v["relative"])for v in evidence)<1.e-5
    from .fil120 import MODE
    summary=[]
    for g in ("14","4"):
        for k in MODE:
            r=[x for x in rows if x["gap"]==g and x["arm"]==k]
            assert len(r)==12
            rec=dict(gap=g,arm=k)
            for f in ("error","external"):
                rec[f]=np.mean([float(v[f])for v in r])if r[0][f]else ""
            summary.append(rec)
        for grp in ("main","proxy"):
            v=[float(r[grp])for r in prior if r["gap"]==g]
            print(g,grp,np.mean(v),np.std(np.array(v).reshape(8,12).mean(1),ddof=1))
    for k in ("rel","replay","peak","context","flat"):
        vals=[float(r[k])for r in audit]
        print(k,max(vals),sum(vals))
    print("max cross",max(float(v["relative"])for v in evidence))
    names=[]
    for nm,r in zip(("macro","development","omission","prior","audit"),(summary,rows,evidence,prior,audit)):
        table(root/(nm+".csv"),r)
        names.append(nm+".csv")
    archive(home,root,names,"pack120_")


if __name__=="__main__":
    job,path=sys.argv[1:]
    collect(Path(path),Path(job))
