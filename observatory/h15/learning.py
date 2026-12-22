"""Compare matched training budgets on historical panels only."""
import json,numpy as np,torch,time,sys
from pathlib import Path
from . import protocol as P,reader,panels,fit,source
from .ranges import write

def summarize(path):
    records=json.loads(path.read_bytes())
    stats={}
    for n in P.PLANS:
        for method in sorted(set(d["arm"]for d in records.values())):
            rows=[d for d in records.values()if d["layout"]==n and d["arm"]==method]
            if not rows:continue
            q={}
            for k in ("oldAcoustic","oldDev","oldRB"):
                a=[d["diagnostics"][k][0]for d in rows]
                b=[d["fixed"][k][0]for d in rows]
                q[k]=[float(np.mean(a)),float(np.mean(b)),float(np.std(a)),int(np.sum(np.array(a)>b))]
            q["dev"]=float(np.mean([d["dev"]for d in rows]))
            q["updates"]=int(np.mean([d["steps"]for d in rows]))
            q["n"]=len(rows)
            stats[n+"/"+method]=q
    return stats

def criterion(record):
    # The same lower-is-better source objective applies to both geometries.
    # The soft worst-source penalty discourages winning on one solver only.
    scores=[]
    for n,i in zip(P.PLANS,range(2)):
        data=[d for d in record if d["layout"]==n]
        if len(data)!=4:raise ValueError("need four independent development seeds")
        out=[]
        for d in data:
            v=np.array([d["diagnostics"]["source"+str(j)][0]for j in range(i,6,2)])
            out.append(.8*v.mean()+.2*v.min())
        scores.append(float(np.mean(out)))
    return scores

def choose(root,methods):
    candidates={}
    for file,variants in methods.items():
        rows=json.loads((root/(file+".json")).read_bytes())
        for arm in variants:
            values=[d for d in rows.values()if d["arm"]==arm]
            scores=criterion(values)
            # Equal weighting across systems after dividing the percent
            # reductions from Hold by their typical magnitudes.
            val=.5*(scores[0]/18.+scores[1]/24.)
            candidates[arm]=dict(criterion=val,source=scores)
    return dict(sorted(candidates.items(),key=lambda v:-v[1]["criterion"]))

if __name__=="__main__":
    root=Path(sys.argv[1])
    for key in sys.argv[2:]:
        for k,v in summarize(root/(key+".json")).items():
            a=v["oldAcoustic"if k.startswith("FourComb")else"oldDev"]
            print(k,*np.round(a,3),round(v["dev"],4))
