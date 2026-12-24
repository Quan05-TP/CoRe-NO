"""Deterministic decision after the sealed, paired H25 calculations."""
from pathlib import Path
import sys,csv
import numpy as np
from . import geometry as g, resampling as B, integrate as T, inspections
R=g.R
P="pilot"
RULES=("sameBudget","sameAll","current","broad")
STRESS=("Porous","FilterDNS","Discontinuous","Inclusions")


def decisions(c,folder):
    d={(q["budget"],q["task"],q["panel"],q["envelope"],q["choice"]):q
       for q in c.envelope if q["policy"]==P}
    assert len(d)==sum(q["policy"]==P for q in c.envelope)
    results=[]
    joint=[]
    for tag in RULES:
        votes=[]
        for budget in R.BUDGETS:
            def row(panel,kind="field",choice="one"):
                return d[budget,kind,panel,tag,choice]
            primary=[row(k)for k in R.MAIN]
            auxiliary=[row(k)for k in STRESS]
            signed=[row(k,"signed1")for k in g.FAMILY]
            one,each=row("Macro"),row("Macro",choice="perPanel")
            assert one["gain"]+1.e-10>=each["gain"]
            success=all(t["stable"]for t in [*primary,*signed,each,one])
            coverage=all(t["gain"]>=0 for t in auxiliary)
            votes.append((primary,auxiliary,signed,one,each,success and coverage))
            results.append(dict(budget=budget,envelope=tag,
                        primaryStable=sum(t["stable"]for t in primary),
                        signedStable=sum(t["stable"]for t in signed),
                        macroStable=each["stable"],macroOneStable=one["stable"],
                        macroGain=each["gain"],macroLo=each["lo"],macroHi=each["hi"],
                        macroErrorReduction=each["reduction"],macroSingleGain=one["gain"],
                        stressNonLoss=sum(t["gain"]>=0 for t in auxiliary),
                        primaryAndSigned=int(success),allRequired=int(coverage and success)))
        def match(slot,test):
            return " | ".join(t["panel"]for t,v in zip(votes[0][slot],votes[1][slot])
                              if test(t)and test(v))
        nominal=lambda t:t["stable"]
        protected=lambda t:t["gain"]>=0
        joint.append(dict(envelope=tag,primaryStable=match(0,nominal),
            signedStable=match(2,nominal),auxiliaryNonLoss=match(1,protected),
            macroStable=int(all(t[4]["stable"]for t in votes)),
            allRequired=int(all(t[-1]for t in votes))))
    g.table(folder/"decision.csv",results)
    g.table(folder/"joint.csv",joint)
    for d in joint:
        print(d,flush=True)
    return results,joint


def read(f):
    with f.open(encoding="utf8")as h:
        return list(csv.DictReader(h))


def costs(results,folder):
    def key(v):
        return v["mode"],v["arm"],v["seed"],v["budget"]
    train=read(results/"training"/"timing.csv")
    pre=read(results/"prediction"/"times.csv")
    assert len(train)==len(pre)==1408
    a={key(v):v for v in train}
    b={key(v):v for v in pre}
    assert len(a)==1408 and a.keys()==b.keys()
    rows=[]
    for budget in R.BUDGETS:
        for m in R.LAYOUTS:
            for name in R.NAMES:
                keys=[(m,name,str(i),budget)for i in R.SEEDS]
                def cost(x,k):
                    return np.array([float(x[i][k])for i in keys])
                def avg(x,k):
                    return cost(x,k).mean()
                n=cost(a,"steps")
                t=cost(a,"seconds")
                if budget=="time":
                    assert np.all(t<=300.)
                else:
                    assert (n==32768).all()
                setup=avg(a,"setup")
                pred=avg(b,"predict")
                times=[avg(b,k)for k in ("load","cal_pass","cal_fit","adjustment")]
                load,cal,fit,adjust=times
                rows.append(dict(budget=budget,layout=m,arm=name,parameters=int(avg(a,"params")),
                   steps=n.mean(),minimum=int(n.min()),maximum=int(n.max()),
                   moreThan32768=int((n>32768).sum()),lessThan32768=int((n<32768).sum()),
                   examples=avg(a,"examples"),initialization=avg(a,"init"),setup=setup,
                   train=t.mean()-setup,total=t.mean(),peakMiB=avg(a,"peak")/2**20,
                   load=load,calibrationForward=cal,calibrationFit=fit,prediction=pred,
                   adjustment=adjust,forwardUs=1.e6*pred/g.TOTAL,
                   adjustedUs=1.e6*(pred+adjust)/g.TOTAL))
    g.table(folder/"cost.csv",rows)
    print("budget and price",len(rows),flush=True)


def run(root,results,pin):
    folder=results/"final"
    stop=results/"prediction"/"all_predictions25.json"
    study=T.Study(root,stop,pin,folder)
    costs(results,folder)
    c=B.compare_all(study)
    decisions(c,folder)
    inspections.run(study)
    from . import reconcile
    reconcile.audit(folder)
    print("complete",pin,"datasets",len(g.PANEL),"controlled",len(g.FAMILY),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
