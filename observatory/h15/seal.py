"""Check the full registered matrix before any target outcome is unsealed."""
import json,sys,os
from pathlib import Path
import numpy as np
from . import protocol as P,formal,acquire,predict,pack,movie
from .ranges import sha,read,write

STAGES=("main","strict")
POLICIES=("both","wave","flow","channel")
CODE=Path(__file__).resolve().parent

def doc(path):
    return json.loads(path.read_bytes(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))

def inventory():
    index={}
    for kind in STAGES:
        for k,v in formal.listjobs(kind).items():
            index[(kind,k)]=v
    for arm in POLICIES:
        for s in range(8):index[("policy",f"{arm}_{s}")]=(s,arm)
    for mode,name in predict.sets():
        for k in P.ANALYTIC:
            index[("classical",f"{mode}_{name}_{k}")]=(mode,name,k)
    for slot,seed in enumerate(P.SEEDS):
        index[("temporal","actions_"+str(slot))]=("policy",slot)
        for i,n in enumerate(P.PLANS):
            if slot==i:index[("temporal","trace_"+n)]=("trace",i)
            for arm in P.REPLAY:
                index[("temporal",formal.key("both",n,seed,arm))]=("main",slot,n,arm)
    return index

def check_fit(row,cap,seed):
    if (row["cap"]!=cap or row["seed"]!=seed or row["batch"]!=P.BATCH or
        row["fixed_steps"]!=P.FIXED or row["lr"]!=P.RATE or not row["anneal"]):
        raise ValueError("budget")
    checks=row["checks"]
    if (min(checks,key=lambda a:a[2])[0]!=row["chosen"]or
        P.FIXED not in [r[0]for r in checks]or max(r[1]for r in checks)>cap or
        not np.isfinite([r[2]for r in checks]).all() or row["chosen"]>row["steps"]):
        raise ValueError("invalid selection")

def identity(root,kind,stub,v,full=True):
    rel=f"pred/{kind}/{stub}"
    file=root/(rel+".npz")
    meta=doc(root/(rel+".json"))
    if pack.get_digest(file)!=meta["prediction"]:raise ValueError("prediction "+rel)
    d=read(file)
    if any(not np.isfinite(a).all()for a in d.values()):raise ValueError("non-finite "+rel)
    if kind in (*STAGES,"policy"):
        receipt=root/f"weights/{kind}/{stub}.json"
        tr=doc(receipt)
        if full and pack.get_digest(receipt.with_suffix(".pt"))!=tr["sha"]:raise ValueError("snapshot "+rel)
        if "A800" not in tr["hw"]["name"]:raise ValueError("hardware")
    if kind in STAGES:
        slot,mode,name,view,cap,arm,seed=v
        check_fit(tr,cap,seed)
        if (tr["stage"],tr["slot"],tr["mode"],tr["layout"],tr["view"],tr["arm"])!=(kind,slot,mode,name,view,arm):
            raise ValueError("reader record "+rel)
        if (meta["train"],meta["mode"],meta["slot"],meta["arm"],meta["name"],meta["seed"])!=(tr["sha"],mode,slot,arm,name,seed):
            raise ValueError("prediction link "+rel)
        src=formal.sources(root,name,view,mode)
        if (tr["source"]!=src or tr["cal_seconds"]>P.CAL_MAX or len(tr["cal_rate"])!=16):
            raise ValueError("source or calibration "+rel)
        if set(d)!={"raw","early","prob","corrected","scale"} or any(t.shape!=(769,16)for t in d.values()):
            raise ValueError("response shape")
        if d["prob"].min()<0 or d["prob"].max()>1 or d["scale"].min()<0:raise ValueError("probability")
    elif kind=="classical":
        mode,name,k=v
        keys={"SupportKRR","SupportRidge","SupportAKR"} if k=="Support" else {k}
        if (meta["mode"],meta["layout"],meta["method"])!=v or set(d)!=keys:raise ValueError("analytic")
        if any(t.shape!=(769,16)for t in d.values()):raise ValueError("analytic shape")
        if k=="Hold"and d[k].any():raise ValueError("Hold")
    elif kind=="policy":
        slot,stage=v
        actions,view,mode=acquire.specification(stage)
        seed=P.SEEDS[slot]+acquire.OFF
        n=673 if stage=="channel"else 769
        if set(d)!={"action","proxy","value"} or d["value"].shape!=(n,len(actions))or d["proxy"].shape!=(n,len(actions),16):
            raise ValueError("policy shape")
        if list(actions)!=meta["actions"]or tr["seed"]!=seed or meta["slot"]!=slot or meta["stage"]!=stage:
            raise ValueError("policy identity")
        if not np.array_equal(d["action"],d["value"].argmax(1)):raise ValueError("wrong decision")
        for name in actions:
            rec=tr["records"][name]
            check_fit(rec,acquire.BUDGET,seed)
            if rec["source"]!=formal.sources(root,name,view,mode):raise ValueError("policy pool")
    else:
        if v[0]=="policy":
            if (set(d)!={"action"}or d["action"].shape!=(4711,)or not np.isin(d["action"],[0,1]).all()):
                raise ValueError("temporal policy")
        else:
            if any(a.shape!=(4711,16)for a in d.values()):raise ValueError("temporal shape")
            if v[0]=="main":
                if set(d)!={"raw"}or doc(root/f"weights/main/{stub}.json")["sha"]!=meta["train"]:
                    raise ValueError("temporal weights")
            elif set(d)!={"Trace","TraceJ0"}:raise ValueError("temporal analytic")
    return meta["prediction"]

def input_files():
    names=["source.json","query.json","stress/manifest.json","temporal/manifest.json"]
    for folder,actions in (("blind",P.ACQUISITION),("stress",P.PLANS),("temporal",P.PLANS)):
        for key in (*actions,"pilot"):names.append(f"{folder}/{key}.npz")
    return names

def index(root,full=True):
    entries=inventory()
    paths={rel:pack.get_digest(root/rel)for rel in input_files()}
    if (paths["query.json"],paths["stress/manifest.json"],paths["temporal/manifest.json"])!=(P.HOLDOUT,P.STRESS,P.WINDOWS):
        raise ValueError("wrong manifest")
    for stress in False,True:
        z=P.design(root,"pilot",stress)
        for name in (P.PLANS if stress else P.ACQUISITION):
            if not np.array_equal(z,P.design(root,name,stress)[:,:P.PILOT]):raise ValueError("pilot mismatch")
    pilot=movie.data(root,"pilot","cpu").numpy()
    for name in P.PLANS:
        if not np.array_equal(pilot,movie.data(root,name,"cpu").numpy()[:,:16]):raise ValueError("temporal pilot")
    source=doc(root/"source.json")
    if full:
        for k,pin in source["files"].items():
            if pack.get_digest(root/k)!=pin:raise ValueError("source panel "+k)
    for (kind,stub),v in entries.items():
        pin=identity(root,kind,stub,v,full)
        paths[f"pred/{kind}/{stub}.npz"]=pin
        extra=[f"pred/{kind}/{stub}.json"]
        if kind in (*STAGES,"policy"):
            extra.append(f"weights/{kind}/{stub}.json")
            if kind in STAGES:
                tr=doc(root/extra[-1])
                for k in ("fit","design","dev","cal"):
                    ns=[source["counts"][s][k]for s in tr["source"]]
                    if k=="dev":ns=[min(4096,n)for n in ns]
                    if tr["counts"][k]!=ns:raise ValueError("training count")
        for f in extra:paths[f]=pack.get_digest(root/f)
    actual={f.relative_to(root).as_posix()for f in (root/"pred").glob("*/*")if f.is_file()}
    if actual!={k for k in paths if k.startswith("pred/")}:raise ValueError("unregistered prediction")
    return paths

def programs():
    return {p.name:sha(p.read_bytes().replace(b"\r\n",b"\n"))
            for p in sorted(CODE.iterdir())if p.suffix in (".py",".sh")or p.name=="PROTOCOL.md"}

def lock(root):
    if (root/"answers").exists() or (root/"labels").exists():raise ValueError("outcomes on compute node")
    record=dict(files=index(root,True),code=programs(),primary=P.PRIMARY,plans=P.PLANS,seeds=P.SEEDS)
    write(root/"seal.json",record)
    print(pack.get_digest(root/"seal.json"),len(record["files"]))

def verify(root,pin):
    file=root/"seal.json"
    if len(pin)!=64 or pack.get_digest(file)!=pin:raise ValueError("wrong seal")
    expected=doc(file)
    code=programs()
    for name,digest in expected["code"].items():
        if code.get(name)!=digest:raise ValueError("locked code changed "+name)
    actual=index(root,False)
    if actual!=expected["files"]:raise ValueError("outputs or inputs changed")
    if expected["primary"]!=P.PRIMARY or expected["plans"]!=list(P.PLANS)or expected["seeds"]!=list(P.SEEDS):
        raise ValueError("inconsistent protocol")
    return expected

if __name__=="__main__":
    if len(sys.argv)==2:lock(Path(sys.argv[1]))
    else:verify(Path(sys.argv[1]),sys.argv[2]);print("all predictions verified")
