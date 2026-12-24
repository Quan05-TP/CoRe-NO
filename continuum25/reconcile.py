"""Cross-check paired and unpaired score tables through independent identities."""
from pathlib import Path
import sys,math
import numpy as np
from . import judgement as J,geometry as g,resampling as B
R=g.R


def same(a,b):
    a,b=float(a),float(b)
    if math.isnan(a)and math.isnan(b):
        return
    if not math.isclose(a,b,abs_tol=1.e-9,rel_tol=1.e-8):
        raise ValueError(("disagreement",a,b))


def index(rows,fields):
    out={}
    for a in rows:
        key=tuple(a[f]for f in fields.split())
        assert key not in out
        out[key]=a
    return out


def independent(table,field):
    return sum(float(x[field])for x in table)


def audit(folder):
    def rows(k):
        return J.read(folder/(k+".csv"))
    key="budget policy task panel reader"
    paired=index(rows("paired"),key)
    reps=index(rows("replicates"),key)
    assert len(reps)==len(paired)==(8*137+9*94)*6
    fields=index(rows("fields"),key)
    assert len(fields)==6*7*137
    intervals=index(rows("interventions"),key+" resolution age")
    assert len(intervals)==6*25*3*94
    for k,q in paired.items():
        v=[float(reps[k]["r%d"%i])for i in range(g.NS)]
        risk=sum(v)/g.NS
        same(risk,q["opponentRisk"])
        same(100.*(1.-risk),q["skill"])
        if k[3]=="Macro":
            same(risk,sum(float(paired[k[:3]+(p,k[4])]["opponentRisk"])*w
                                for w,p in zip(R.WT,R.MAIN)))
        elif k[2]=="field":
            d=fields[k]
            same(d["skill"],q["skill"])
            same(g.ratio(float(d["rmse"]),float(d["hold"])),risk)
            assert 0<=float(d["hit"])+float(d["ties"])<=1.+1.e-12
            if k[3]=="Collision":
                same(50.*float(d["rmse"]),d["kelvin"])
            if k[4]=="Hold":
                same(d["skill"],0.)
                same(d["ties"],1.)
        else:
            d=intervals[k+("all","all")]
            same(q["skill"],d["skill"])
            f=g.FAMILY.index(k[3])
            for metric in ("sse","energy"):
                bymesh=[intervals[k+(str(a),"all")]for a in g.RESOLUTION[f]]
                same(d[metric],independent(bymesh,metric))
                if f==2:
                    ages=[intervals[k+("all",str(a))]for a in g.AGES]
                    same(d[metric],independent(ages,metric))
        if k[3]in B.DESCRIPTIVE:
            assert math.isnan(float(q["lo"]))and not int(q["stable"])
    for t in rows("envelopes"):
        k=tuple(t[f]for f in "budget policy task panel".split())
        if t["choice"]=="one":
            same(paired[k+(t["reader"],)]["gain"],t["gain"])
        else:
            assert k[3]=="Macro"
            z=sum(w*float(paired[k[:3]+(p,h)]["opponentRisk"])
                       for w,p,h in zip(R.WT,R.MAIN,t["reader"].split(" | ")))
            same(z,t["opponentRisk"])
        assert int(t["stable"])==int(float(t["least"])>0 and float(t["lo"])>0)
    for tag in R.BUDGETS:
        def read(k):
            return rows(tag+"/"+k)
        columns="policy panel event region forecaster"
        rates=index(read("recovery"),columns)
        total=0
        for q in read("retained"):
            if float(q["coverage"])==1:
                t=rates[tuple(q[k]for k in columns.split())]
                same(q["hit"],t["hit"])
                if t["forecaster"]=="half":
                    same(t["brier"],.25)
                    if int(t["defined"]):
                        same(t["auroc"],.5)
                if t["event"]=="field"and t["region"]=="central"and t["panel"]in g.PANEL:
                    u=fields[tag,q["policy"],"field",q["panel"],R.PRIMARY]
                    for f in ("rmse","hold","skill","hit"):
                        same(u[f],q[f])
                total+=1
        assert total==len(rates)==3*(10*5*4+3*3*2)
        tally={}
        for q in read("bins"):
            k=tuple(q[i]for i in columns.split())
            count=int(q["predictions"])
            tally.setdefault(k,np.zeros(3))
            if count:
                tally[k]+=np.array([1.,float(q["forecast"]),float(q["observed"])])*count
        for k,(n,f,r)in tally.items():
            z=rates[k]
            assert n==int(z["rowsPerSeed"])*g.NS
            same(f/n,z["p"])
            same(r/n,z["hit"])
        # Independent deep-band pooling must reproduce the central SSE.
        phase={}
        for q in read("paths"):
            if q["depth"]!="deep":
                continue
            k=(tag,q["policy"],"field",q["panel"],q["reader"])
            if q["band"]=="all":
                same(q["last_skill"],fields[k]["pooled"])
            phase.setdefault(k,{})[q["band"]]=q
        assert len(phase)==3*7*len(g.PROFILES)*2
        for k,p in phase.items():
            for name in ("truth","pred","error","q_truth","q_pred","q_error","last_error","cross"):
                same(p["all"][name],float(p["mean"][name])+float(p["residual"][name]))
    for q in rows("ceiling"):
        if q["path"]in ("full","adjusted")and q["strength"]=="all":
            p=R.PRIMARY if q["path"]=="adjusted"else R.RAW
            k=q["budget"],q["policy"],"signed"+q["contrast"],q["family"],p
            same(q["skill"],paired[k]["skill"])
    recovery_cache={}
    for q in rows("brier_pairs"):
        if q["panel"]=="Macro":
            continue
        filename=q["budget"]+"/recovery"
        if filename not in recovery_cache:
            recovery_cache[filename]=index(rows(filename),"policy panel event region forecaster")
        cols=recovery_cache[filename]
        here="pilot",q["panel"],q["action"],q["region"],q["model"]
        same(q["brier"],cols[here]["brier"])
    print("independent checks passed",len(paired),len(fields),len(intervals),flush=True)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
