"""Development summaries across scale, fronts, paired evidence and consensus."""
from pathlib import Path
import numpy as np,sys,csv
from .registry import SLOTS,ar,table
from .report69 import archive
from .wrap81 import merge


def pack(home,root):
    rows=[]
    out=[]
    for stage,parts,count in (("spectrum86a",6,24*21),("front87a",6,30*31),
            ("resolve88a",8,24*3*8*32),("bridge89a",8,24*3*8*40),
            ("eval90a",8,24*(26+40+24+14+12+10))):
        p=home/stage
        data=merge(p/f"summary{i}.csv"for i in range(parts))
        assert len(data)==count,(stage,len(data),count)
        assert len(set(tuple(v[k] for k in sorted(v) if k in
                  ("gap","panel","mode","scenario","arm","clock","slot")) for v in data))==len(data)
        assert all(np.isfinite(float(v["error"]))for v in data)
        out.append(stage[:-1]+".csv")
        table(root/out[-1],data)
        for f in p.glob("*.json"):
            md=ar.get(f)
            assert md["sha"]==ar.stamp(f.with_suffix(".npz"))
        print(stage,len(data),flush=True)
        for g in (14,4):
            for tick in sorted(set(v.get("clock","")for v in data)):
                for tag in sorted(set(v.get("scenario","")for v in data)):
                    by={}
                    for v in data:
                        if (int(v["gap"]),v.get("clock",""),v.get("scenario",""))!=(g,tick,tag):continue
                        if v.get("panel","")in ("Travel","Bend","Null"):continue
                        by.setdefault(v["arm"],[]).append(v)
                    for arm,z in by.items():
                        def avg(k):return np.mean([float(v[k])for v in z])if z[0].get(k,"")!=""else ""
                        rows.append(dict(stage=stage[:-1],gap=g,clock=tick,scenario=tag,
                              arm=arm,n=len(z),error=avg("error"),full=avg("full"),lower=avg("lower"),
                              swapped=avg("swapped"),contrast=avg("contrast"),cosine=avg("cosine")))
    for tag,stage,name,count in (("replicate","history88a","replicate",8*24*3),("pairs","verify90a","diagnose",24*24)):
        z=merge(home/stage/f"{name}{i}.csv"for i in SLOTS)
        assert len(z)==count
        out.append(tag+".csv")
        table(root/out[-1],z)
        key="ratio"if tag=="replicate"else"mismatch"
        print(tag,len(z),max(float(v[key])for v in z),flush=True)
    table(root/"macro.csv",rows)
    archive(home,root,out+["macro.csv"],"pack90_")


if __name__=="__main__":
    dest,path=sys.argv[1:]
    pack(Path(path),Path(dest))
