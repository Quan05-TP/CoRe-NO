"""Recheck sizes and export aggregate development summaries on the cluster."""
import sys,csv,numpy as np
from pathlib import Path
from .registry import ar,table
from .report69 import archive
from .wrap81 import merge

SETS=(("phase","propagate93a","summary",8,576),
      ("identical","propagate93a","pairs",8,576),
      ("direction","propagate93a","direction",8,1536),
      ("history","review98a","summary",8,22272),
      ("diagnose","review98a","audit",0,120),
      ("identity","review98a","pairdev",0,2400),
      ("elapsed","speed98b","elapsed",8,800),
      ("vary","offgrid99b","scores",8,768),
      ("matched","matched100a","cost",8,1152),
      ("front","ridge101a","dev",4,576),
      ("kernel","spectral102a","dev",4,720))


def pack(root,home):
    names=[]
    overview=[]
    for role,stage,tag,lanes,count in SETS:
        p=home/stage
        records=merge(p/f"{tag}{i}.csv"for i in range(lanes)) if lanes else merge([p/f"{tag}.csv"])
        assert len(records)==count,(role,len(records),count)
        if role in ("front","phase","kernel"):
            for f in sorted(p.glob("*.json")):
                assert ar.get(f)["sha"]==ar.stamp(f.with_suffix(".npz"))
        names.append(role+".csv")
        table(root/names[-1],records)
        print(role,len(records),flush=True)
        if role in ("diagnose","direction"):continue
        if role in ("matched","vary"):
            for gap in ("14","4"):
                for k in sorted({r["law"]for r in records})+["overall"]:
                    for arm in sorted({r.get("arm",r.get("free"))for r in records}):
                        a=[r for r in records if r["gap"]==gap and
                           (r["law"]==k or k=="overall")and r.get("arm",r.get("free"))==arm]
                        def arr(t):return np.array([float(r[t])for r in a])
                        assert len(a)in (24,192)
                        e=arr("e").sum()/arr("d").sum()
                        overview.append(dict(stage=role,group=k,gap=gap,arm=arm,n=len(a),
                            pooled=e,clock=np.mean(arr("delay")==arr("elapsed")),
                            median_period_error=np.median(abs(arr("estimate")-arr("length"))),
                            median_time=np.median(arr("seconds")),mean_time=np.mean(arr("seconds"))))
                        if k=="overall":print(gap,arm,*[round(float(x),4)for x in list(overview[-1].values())[5:]])
        if role=="elapsed":
            for k in ("StateAndEvidence","MatchedStateBank","Bridge","AKR","TraceLibraryBatch"):
                for n in ("1","4"):
                    a=[float(r["median_ms"])for r in records if r["batch"]==n and r["method"]==k]
                    assert len(a)==16
                    print(k,n,round(float(np.median(a)),3))
    table(root/"period.csv",overview)
    archive(home,root,names+["period.csv"],"pack102_")


if __name__=="__main__":
    dest,home=sys.argv[1:]
    pack(Path(dest),Path(home))
