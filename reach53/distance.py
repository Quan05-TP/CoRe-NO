"""Retrospective accounting from the public, hash-checked H53 extracts.

All diagnostics concern frozen predictions. No model selection, target
calibration, statistical tests or claim about the best possible estimator.
"""
from pathlib import Path
from collections import defaultdict
import math,statistics,sys
from .archive import get,stamp
from .release import csv_rows,record,H

BANDS=("first","remaining","spatial")
GAPS=(4,8,14)
RECORD="b3380883ced76676b2f4c5c5c70194c838178b92a489c39612b399ffca4d60f5"


def checked(root,tick,name):
    path=f"{tick}/{name}.csv"
    source=root/"record.json"
    assert stamp(source)==RECORD
    r=get(source)
    assert r["seal"]==H and stamp(root/path)==r["files"][path],path
    return csv_rows(root/path)


def close(a,b,eps=5.e-9):
    if not math.isclose(a,b,rel_tol=eps,abs_tol=eps*1.e-4):
        raise ValueError((a,b))


def terms(q):
    t,f,d=map(float,(q["target2"],q["fit2"],q["inner"]))
    assert t>0 and f>=0
    raw=(t+f-2*d)/t
    oracle=1.-(d*d/(t*f)if f>0 else 0.)
    sacrifice=(f-d)**2/(t*f)if f>0 else 0.
    if f==0:assert d==0.
    assert -1.e-10<=oracle<=1. and raw>=-1.e-10
    close(raw,oracle+sacrifice)
    close(raw,1.-float(q["reduction"]))
    close(float(q["corrected"]),1.-oracle)
    return t,raw,oracle


def split(rows):
    target,raw,oracle=terms(rows["spatial"])
    (a,x,u),(b,y,v)=(terms(rows[k])for k in BANDS[:2])
    close(target,a+b)
    low=a/target
    high=b/target
    close(raw,low*x+high*y)
    sep=low*u+high*v
    assert sep<=oracle+1.e-8 and oracle<=raw+1.e-8
    return dict(target=target,low_share=low,low_raw=low*x,high_raw=high*y,raw=raw,
                scalar_limit=oracle,split_limit=sep,low_unaligned=low*u,high_unaligned=high*v,
                scalar_saving=raw-oracle,split_saving=raw-sep,
                rms_risk=float(rows["spatial"]["risk"]))


def modes(root,tick):
    rows=checked(root,tick,"modes")
    sources=defaultdict(dict)
    for q in rows:
        if q["band"]not in BANDS or q["group"]=="main":continue
        j=q["panel"],q["model"],int(q["group"][1:])
        assert q["band"]not in sources[j]
        sources[j][q["band"]]=q
    assert len(sources)==6*48*3
    out=[]
    for (name,model,gap),z in sorted(sources.items()):
        a=split(z)
        origin=split(sources[name,model,4])
        close(a["target"],origin["target"])
        excess=a["raw"]-origin["raw"]
        low=a["low_raw"]-origin["low_raw"]
        high=a["high_raw"]-origin["high_raw"]
        close(excess,low+high)
        out.append(dict(clock=tick,panel=name,model=model,gap=gap,**a,
                    added=excess,added_low=low,added_high=high,
                    low_fraction_of_increase=low/excess if excess>1.e-10 else ""))
    return out


def design(root,tick):
    cells=checked(root,tick,"cell")
    groups=defaultdict(dict)
    for q in cells:
        if (q["layout"],q["lag"],q["condition"])!=("main","0","clean"):continue
        j=q["panel"],q["model"],int(q["gap"])
        site=int(q["spacing"]),int(q["step"])
        assert site not in groups[j]
        groups[j][site]=float(q["spatial"])
    assert len(groups)==6*48*3
    risks={(q["panel"],q["model"],q["endpoint"]):float(q["spatial"])
           for q in checked(root,tick,"risks")}
    out=[]
    for (name,model,g),table in sorted(groups.items()):
        a,b,c,d=(table[i,j]for i in (1,2)for j in (1,2))
        close((a+b+c+d)/4.,risks[name,model,"far"if g==14 else "d"+str(g)])
        out.append(dict(clock=tick,panel=name,model=model,gap=g,
            mid=(a+c)/2.,past=(b+d)/2.,past_minus_mid=((b-a)+(d-c))/2.,
            wide_minus_narrow=((c-a)+(d-b))/2.,interaction=(d-c)-(b-a)))
    return out


def calibration(root,tick):
    x=defaultdict(list)
    for q in checked(root,tick,"reliability"):
        j=q["panel"],q["model"],q["group"],q["band"]
        x[j].append(q)
    out=[]
    for j,v in sorted(x.items()):
        assert len(v)==len({r["seed"]for r in v})==8
        a,b,g,k=j
        m={n:statistics.mean(float(q[n])for q in v)
           for n in ("coverage","prob","win","auc","brier","constant_brier","ece","rank_radius")}
        # Empirical prevalence is privileged and never a deployment rule.
        out.append(dict(clock=tick,panel=a,model=b,group=g,band=k,**m,
                        excess_brier=m["brier"]-m["constant_brier"],
                        confidence_bias=m["prob"]-m["win"]))
    return out


def write(root,dest):
    for f,fn in (("components",modes),("design",design),("confidence",calibration)):
        rows=fn(root,"time")+fn(root,"fixed")
        record(dest/(f+".csv"),rows)
        print(f,len(rows))


if __name__=="__main__":
    write(*map(Path,sys.argv[1:]))
