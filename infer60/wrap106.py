"""Aggregate prior comparisons on the supercomputer. Exclude the test directory."""
import sys,numpy as np
from pathlib import Path
from .registry import ar,table
from .report69 import archive
from .wrap81 import merge


def collect(root,home):
    names=[]
    results=[]
    for label,sub,kind,indices,num in (
            ("dilation","scaled103a","score",range(8),48*36),
            ("spatial","spatial104b","dev",range(8),24*3*8*20),
            ("reader","reading105a","report",range(8),24*3*8*26),
            ("elapsed","time105a","cost",(2,3),80),
            ("inputs","smoke106b","tests",(0,1),2)):
        base=home/sub
        z=merge(base/f"{kind}{j}.csv"for j in indices)
        assert len(z)==num,(label,len(z),num)
        if label=="dilation":
            info=sorted(base.glob("*.json"))
            assert len(info)==48
            for f in info:assert ar.get(f)["sha"]==ar.stamp(f.with_suffix(".npz"))
        names.append(label+".csv")
        table(root/names[-1],z)
        print(label,len(z),flush=True)
        if label=="elapsed":
            for g in ("14","4"):
                for t in ("1","10"):
                    for role in ("local","free","packet","frozen"):
                        x=[float(v["seconds"])for v in z if
                           (v["gap"],v["ticks"],v["role"],v["warmup"])==(g,t,role,"0")]
                        assert len(x)==4
                        print("seconds",g,t,role,"%.4f"%np.median(x))
        if label!="reader":continue
        for clk in ("early","fixed","time"):
            for g in ("14","4"):
                panel=sorted({v["panel"]for v in z})
                for n in panel+["all","sim","public"]:
                    use=(panel if n=="all"else ["Alfven","Exchange","Internal","ZK","Cattaneo","Plate"]
                         if n=="sim"else ["Scatter","Thermal","Elastic","Vortex","Drop","Arena"]
                         if n=="public"else [n])
                    a=[v for v in z if v["panel"]in use and v["clock"]==clk and v["gap"]==g]
                    fields=sorted({v["arm"] for v in a})
                    assert len(a)==len(use)*len(fields)*8
                    m={}
                    for arm in fields:
                        b=[v for v in a if v["arm"]==arm]
                        def avg(k):return np.mean([float(v[k])for v in b])
                        score=avg("error")
                        m[arm]=score
                        per=[np.mean([float(v["error"])for v in b if int(v["slot"])==i])for i in range(8)]
                        results.append(dict(gap=g,selection=clk,study=n,arm=arm,n=len(b),error=score,
                             full=avg("full"),seed_sd=np.std(per,ddof=1),power=avg("active"),gate=avg("gate"),
                             confident=avg("high")))
                    if n in ("all","sim","public")or (clk=="time" and g=="14"):
                        show=("Observable","NoTransfer","NoState","NoComponent","Grid","MeanOnly")
                        print(g,clk,n,*["%.5f"%m[k] for k in show])
    table(root/"macro.csv",results)
    archive(home,root,names+["macro.csv"],"pack106_")


if __name__=="__main__":
    dest,path=sys.argv[1:]
    collect(Path(dest),Path(path))
