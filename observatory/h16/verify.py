"""Public paired-risk replay and consistency checks for the H16 results."""
from pathlib import Path
import sys
import numpy as np
from observatory.h15.ranges import sha,put,write,read
from observatory.h15.publish import equal
from . import blind_protocol as B,seal,score,tournament as T,nominate

def file(folder,rel,pin):
    if Path(rel).is_absolute()or ".." in Path(rel).parts:raise ValueError("relative path")
    buf=(folder/rel).read_bytes()
    if sha(buf)!=pin:raise ValueError(rel)
    return buf

def check(folder):
    summary=seal.doc(folder/"summary.json")
    pin=summary["pin"]
    file(folder,"seal.json",pin)
    frozen=seal.doc(folder/"seal.json")
    if len(frozen["files"])!=3758 or frozen["input"]!=B.PIN:raise ValueError("inventory")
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
    selection=nominate.evaluate(dev)
    selection.update(dev=decision["dev"],supply=frozen["files"]["supply.json"],input=B.PIN)
    equal(selection,decision)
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
        for arm in [primary,*T.library(mode,primary)["all"][1]]:
            a,b=[group[name+"/"+arm]for name in B.PLANS]
            if not np.all((a==group[arm])|(b==group[arm])):raise ValueError(arm)
        risks[mode]=group
    equal(score.transfer(risks,primary,summary["draws"]),seal.doc(folder/"ablation.json"))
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
