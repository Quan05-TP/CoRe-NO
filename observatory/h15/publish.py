"""Publish risk tensors, independently replay every rank, and verify receipts.

No input fields or signed pressure or temperature answers are exported.
Repeated starts are anonymous integers with equality preserved.
"""
from pathlib import Path
import sys,json
import numpy as np
from . import panels_score as ps,contest,resample as rs,score,protocol as P,seal
from .ranges import put,write,npfile,read,sha

def export(join,dest):
    _,starts=np.unique(join["initial"],return_inverse=True)
    subs=join["subsets"]
    npfile(dest/"design.npz",block=join["block"],initial=starts.flatten(),**subs)
    for mode in ("both","flow","wave"):
        views,_=ps.readers(join,mode)
        action=ps.policies(join,mode)["action"]
        raw=contest.risk_table(join["response"],views,action,mode)
        npfile(dest/(mode+".npz"),methods=np.asarray(list(raw)),risk=np.stack(list(raw.values())),
               choices=action.astype("i1"))
        del views,raw

def replay(folder,reps=10000):
    meta=read(folder/"design.npz")
    block=meta["block"]
    starts=meta["initial"]
    assert len(block)==len(starts)==769 and len(set(starts))==535
    stats={}
    store={}
    for mode in ("both","flow","wave"):
        panel=read(folder/(mode+".npz"))
        a=panel["risk"]
        if a.shape!=(len(panel["methods"]),8,769)or not np.isfinite(a).all():
            raise ValueError("risk array")
        if (a<0).any()or panel["choices"].shape!=(8,769):raise ValueError("invalid replay")
        t={str(tag):v for tag,v in zip(panel["methods"],a)}
        if len(t)!=len(a)or not np.isin(panel["choices"],(0,1)).all():raise ValueError(mode)
        # The active scalar must equal the risk of exactly one action.
        for m in [P.PRIMARY,*contest.library(mode)["all"][1]]:
            left,right=[t[x+"/"+m]for x in P.PLANS]
            np.testing.assert_array_equal(t[m],np.where(panel["choices"]==0,left,right))
        for k in contest.subsets(mode):
            ids=meta[k]
            kind="thermal"if k in ("Thermal","Official","AllThermal")else "pressure"
            if kind=="thermal":
                table={(u,b)for u,b in zip(starts[ids],block[ids])}
                if len(table)!=len(ids)or len(set(starts[ids]))*7!=len(ids):raise ValueError(k)
            state,draws=contest.score_one(t,ids,meta,kind,mode,reps)
            stats[mode+"/"+k]=state
            if k in ("Pressure","Thermal"):store[mode,k]=state["comparisons"],draws
    macro=dict(both=rs.combine([store["both",k]for k in ("Pressure","Thermal")]),
               excluded=rs.combine([store["flow","Pressure"],store["wave","Thermal"]]))
    return dict(details=stats,macro=macro,draws=reps)

def equal(left,right):
    if isinstance(left,dict):
        if not (isinstance(right,dict)and left.keys()==right.keys()):raise ValueError("keys")
        for k in left:equal(left[k],right[k])
    elif isinstance(left,(list,tuple)):
        if len(left)!=len(right):raise ValueError("length")
        for a,b in zip(left,right):equal(a,b)
    elif isinstance(left,float):
        if not abs(left-right)<=1.e-9*(1.+abs(left)):raise ValueError((left,right))
    elif left!=right:raise ValueError((left,right))

def check(folder):
    summary=seal.doc(folder/"receipt.json")
    for rel,k in summary["artifacts"].items():
        if sha((folder/rel).read_bytes())!=k:raise ValueError(rel)
    if sha((folder/"seal.json").read_bytes())!=summary["pin"]:raise ValueError("seal")
    frozen=seal.doc(folder/"seal.json")
    if len(frozen["files"])!=2941:raise ValueError("inventory")
    for n,digest in frozen["code"].items():
        path=Path(__file__).parent/n
        if sha(path.read_bytes().replace(b"\r\n",b"\n"))!=digest:raise ValueError(n)
    restored=replay(folder/"risk",summary["draws"])
    equal(restored,seal.doc(folder/"tournament.json"))
    equal(summary["verdict"],score.verdict(restored))
    print("Verified",len(restored["details"]),"comparisons with",restored["draws"],"resamples",summary["pin"])

def release(curator,root,pin,report,dest):
    join=ps.load(curator,root,pin)
    export(join,dest/"risk")
    summary=seal.doc(report/"summary.json")
    if summary["seal"]!=pin or summary["primary"]!=P.PRIMARY:raise ValueError("report")
    for rel,tag in summary["files"].items():
        b=(report/rel).read_bytes()
        if sha(b)!=tag:raise ValueError(rel)
        put(dest/rel,b)
    put(dest/"summary.json",(report/"summary.json").read_bytes())
    put(dest/"seal.json",(root/"seal.json").read_bytes())
    pins={f.relative_to(dest).as_posix():sha(f.read_bytes())for f in sorted(dest.rglob("*"))
          if f.is_file()and f.name!="receipt.json"}
    write(dest/"receipt.json",dict(pin=pin,artifacts=pins,draws=summary["resamples"],verdict=summary["verdict"]))
    check(dest)

if __name__=="__main__":
    if len(sys.argv)==2:check(Path(sys.argv[1]))
    elif len(sys.argv)==6:release(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
    else:raise SystemExit("RESULTS or CURATOR SEALED PIN REPORT RESULTS")
