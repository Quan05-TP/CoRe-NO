"""Public paired-risk replay and consistency checks for the H19 results."""
from pathlib import Path
import sys
import numpy as np
from observatory.h15.ranges import sha,put,write,read
from observatory.h15.publish import equal
from . import matrix as B,seal,score,tournament as T,nominate

def file(folder,rel,pin):
    if Path(rel).is_absolute()or ".." in Path(rel).parts:raise ValueError("relative path")
    buf=(folder/rel).read_bytes()
    if sha(buf)!=pin:raise ValueError(rel)
    return buf

def check(folder):
    summary=seal.doc(folder/"summary.json")
    if summary["draws"]!=10000:raise ValueError("resampling plan")
    base=Path(__file__).parent
    for label,tag in (("PREDICTION",summary["pin"]),("NOMINATION",sha((folder/"nomination.json").read_bytes()))):
        if (base/(label+"_SHA256.txt")).read_text().strip()!=tag:raise ValueError("commitment "+label)
    pin=summary["pin"]
    file(folder,"seal.json",pin)
    frozen=seal.doc(folder/"seal.json")
    if len(frozen["files"])!=seal.total() or frozen["input"]!=B.PIN:raise ValueError("inventory")
    programs=seal.programs()
    for k,h in frozen["programs"].items():
        if programs.get(k)!=h:raise ValueError("source "+k)
    for rel,digest in summary["files"].items():file(folder,rel,digest)
    for rel in ("supply.json","nomination.json","blind/manifest.json"):
        file(folder,rel,frozen["files"][rel])
    decision=seal.doc(folder/"nomination.json")
    primary=frozen["primary"]
    if decision["primary"]!=primary or primary!=summary["primary"]:raise ValueError("nominee")
    dev={}
    for key,digest in decision["dev"].items():
        rel="mechanism/"+key+".json"
        if frozen["files"][rel]!=digest:raise ValueError("dev receipt")
        file(folder,rel,digest)
        dev[key]=seal.doc(folder/rel)
    selection=nominate.confirm(dev,frozen["files"]["supply.json"])
    selection.update(dev=decision["dev"],supply=frozen["files"]["supply.json"],input=B.PIN)
    equal(selection,decision)
    import csv,io
    from . import uncertainty as U
    samples=read(folder/"stress.npz")
    repeated=U.record(samples["trace"],samples["methods"])
    stored=list(csv.DictReader(io.StringIO((folder/"guarantee.csv").read_text())))
    if len(stored)!=len(repeated):raise ValueError("guarantee inventory")
    for rec,expected in zip(stored,repeated):
        for name,value in expected.items():
            if value is None or isinstance(value,str):
                if (value or "")!=rec[name]:raise ValueError("guarantee record")
            elif not np.isclose(value,float(rec[name]),rtol=1.e-6,atol=5.e-9):
                raise ValueError(("guarantee",rec["model"],name,value,rec[name]))
    from . import separation
    fields=read(folder/"patch.npz")
    stats=separation.results(fields["pred"],fields["methods"])
    earlier=list(csv.DictReader(io.StringIO((folder/"patch.csv").read_text())))
    if len(earlier)!=len(stats):raise ValueError("patch inventory")
    for p,q in zip(earlier,stats):
        for k,v in q.items():
            if isinstance(v,str):
                if p[k]!=v:raise ValueError("patch label")
            elif not np.isclose(float(p[k]),v,rtol=1.e-6,atol=5.e-9):
                raise ValueError(("patch",q["model"],k,p[k],v))
    expected=T.restore(folder/"risk",primary,summary["draws"])
    equal(expected,seal.doc(folder/"tournament.json"))
    equal(expected["verdict"],summary["verdict"])
    risks={}
    for mode in B.REGIMES:
        panel=read(folder/"risk"/(mode+".npz"))
        if not np.isfinite(panel["rmse"]).all()or (panel["rmse"]<0).any():
            raise ValueError("invalid risk")
        group={str(k):v for k,v in zip(panel["methods"],panel["rmse"])}
        if len(group)!=len(panel["methods"]):raise ValueError("repeated method")
        required=[primary,*T.library(mode,primary)["all"][1]]
        keys=set(k+arm for k in ("","legacy/",*[name+"/"for name in B.PLANS])for arm in required)
        keys.update(k+"/"+arm for k in ("early",*T.DECISIONS)for arm in B.ARMS[mode])
        if set(group)!=keys:raise ValueError("risk inventory")
        # Check existence of a *shared* layout decision for every seed and
        # episode, including methods that happen to tie on both designs.
        options={prefix:np.ones((2,8,B.QUERY_N),bool)for prefix in ("","legacy/")}
        for arm in required:
            a,b=[group[name+"/"+arm]for name in B.PLANS]
            for prefix in ("","legacy/"):
                options[prefix]&=np.stack([a,b])==group[prefix+arm]
        if not all(x.any(0).all()for x in options.values()):raise ValueError("differing policy")
        risks[mode]=group
    equal(score.transfer(risks,panel,summary["draws"]),seal.doc(folder/"ablation.json"))
    print("Verified",primary,pin,summary["draws"],len(dev),expected["verdict"])

def release(replay,pin,report,dest):
    frozen=seal.verify(replay,pin)
    summary=seal.doc(report/"summary.json")
    if summary["pin"]!=pin or summary["primary"]!=frozen["primary"]:raise ValueError("report")
    for rel,digest in summary["files"].items():put(dest/rel,file(report,rel,digest))
    put(dest/"summary.json",(report/"summary.json").read_bytes())
    put(dest/"seal.json",file(replay,"seal.json",pin))
    for rel,digest in frozen["files"].items():
        if rel.startswith("mechanism/") or rel in ("supply.json","nomination.json","blind/manifest.json"):
            put(dest/rel,file(replay,rel,digest))
    check(dest)

if __name__=="__main__":
    if len(sys.argv)==2:check(Path(sys.argv[1]))
    elif len(sys.argv)==5:release(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
    else:raise SystemExit("RESULTS or SEALED PIN REPORT RESULTS")
