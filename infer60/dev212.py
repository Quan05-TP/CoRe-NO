"""H212. Analyze only the opened 24 development blocks."""
from pathlib import Path
import sys,torch,numpy as np
from . import dev211 as r,dev205 as a,engine200 as u,linear202 as l,kernel208 as k,engine206 as w
from .registry import ar,save,table
from .design80 import ctr,rms
from .report69 import archive
FILES=("nonlinear","analytic","base","fine","kernel","frozen")
SOURCE=("dev200a","dev202b","dev211a","dev211a","dev211a","dev211a")
SECOND=("dev205a","dev205a","dev2062","dev211a","dev208a","dev205a")


def get(home,j,device):
    assert 0<=j<24
    vals={}
    for key,path in zip(FILES,SOURCE if j<16 else SECOND):
        name=key if path in ("dev211a","dev205a")else "out"
        row=j-16 if j>=16 and path!="dev211a"else j
        f=home/path/f"{name}{row}.npz"
        with np.load(f,allow_pickle=False)as data:
            v={q:torch.as_tensor(data[q],device=device)for q in data.files}
        if "valid" not in v:v["valid"]=torch.ones(len(v["pred"]),device=device,dtype=torch.bool)
        vals[key]=v
    return vals


def gather(home,device="cuda"):
    for i in range(8):
        for j,p,h,q,y in r.cases(home,i):
            assert r.SUBJECTS[j]==p
            yield j,p,q.to(device),get(home,j,device),y().to(device)


def run(root,home):
    rows=[]
    for j,p,q,x,y in gather(home):
        for name,t in x.items():
            if name=="nonlinear":
                get=lambda k:t["info"][...,u.INFO.index(k)]
                errors=[get("mismatch"),get("held"),get("new_error"),get("risk")/get("increment").clamp_min(1.e-9)]
                names=u.VIEW
                at="Moving"
            if name=="frozen":
                get=lambda k:torch.minimum(t["narrow"][...,k],t["wide"][...,k])
                errors=[get(2)+get(3)+.15*get(4),get(1),get(6),get(16)]
                names=a.p.OLD.NAMES
                at="Coupled185"
            if name in ("base","fine"):
                get=lambda k:t["info"][...,w.INFO.index(k)]
                errors=[get("prior"),get("hold"),get("cv"),get("uncert")]
                names=w.VIEW
                at="PRESS"
            if name=="kernel":
                get=lambda z:t["info"][...,k.INFO.index(z)]
                errors=[get("holdout"),get("length"),get("risk"),get("confidence")]
                names=k.VIEW
                at="Flat"
            if name=="analytic":
                get=lambda z:t["info"][...,l.INFO.index(z)].amin(-1)
                errors=[get("symbol"),get("late"),get("cv"),get("radius")]
                names=l.NAMES
                at="Symbol3_Current"
            stats=a.base.metrics(t["pred"],y,names,p)
            value=min(stats,key=lambda x:x["shape"])
            actual=stats[names.index(at)]
            signal=rms(ctr(y)).mean()
            rows.append(dict(panel=p,branch=name,chosen=at,score=actual["shape"],best=value["method"],
                         best_error=value["shape"],signal=float(signal),fail=int((~t["valid"]).sum()),
                         **{f"metric{i}":float(v.median())for i,v in enumerate(errors)}))
    table(root/"summary.csv",rows)
    for p in r.SUBJECTS:
        if p.endswith("1"):continue
        group=[v for v in rows if v["panel"]==p]
        decimal=lambda z:"%.2g"%z
        print(p," ".join("/".join(decimal(v[col])for col in ("score","metric0","metric2"))for v in group))
    archive(home,root,["summary.csv"],"pack212_")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
