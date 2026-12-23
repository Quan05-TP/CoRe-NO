"""Seal the exact configuration, prediction files, receipts and input identities."""
from pathlib import Path
import numpy as np,sys,json
from observatory.h15 import pack,seal as prev
from observatory.h15.ranges import sha,read,write
from . import matrix as B,nominate,stock as supply,predict
from ..h18 import risk as credit
from .registered import open_training

doc=prev.doc
SELF=Path(__file__).resolve().parent
def programs():
    from .uncertainty import histories
    histories()
    files={}
    for name in ("h15","h16","h17","h18","h19"):
        for p in sorted((SELF.parent/name).iterdir()):
            if p.suffix not in (".py",".sh")and p.name!="PROTOCOL.md":continue
            if name!="h19"and p.suffix!=".py":continue
            files[name+"/"+p.name]=sha(p.read_bytes().replace(b"\r\n",b"\n"))
    return files
def check(r,source,mode,name,arm,seed,cap):
    if (r["layout"],r["mode"],r["arm"],r["seed"],r["cap"])!=(name,mode,arm,seed,cap):
        raise ValueError("different variant")
    if r["lr"]!=B.LR or r["batch"]!=B.BATCH or r["fixed_steps"]!=B.FIXED or not r["anneal"]:
        raise ValueError("budget")
    if r["source"]!=list(supply.sources(mode)):raise ValueError("source leakage")
    if r["aux"]!=B.count(mode,arm):raise ValueError("hidden training scope")
    for z in ("fit","dev","design","cal"):
        expected=[source[n]["counts"][z]for n in r["source"]]
        if z=="dev":expected=[min(v,4096)for v in expected]
        if expected!=r["counts"][z]:raise ValueError(("source count",mode,name,z))
    scores=r["checks"]
    if not scores or r["chosen"]!=min(scores,key=lambda a:a[2])[0]:raise ValueError("selection")
    if max(k[1]for k in scores)>cap or B.FIXED not in [k[0]for k in scores]:
        raise ValueError("over budget")
    for k,d,a,v in scores:
        if len(v)!=len(r["source"])or not np.isclose(a,np.mean(v),atol=1.e-9):
            raise ValueError("validation mismatch")

def inventory():
    jobs={}
    for stage in B.STAGES:
        for key,v in B.jobs(stage).items():jobs[stage,key]=v
    for slot in range(len(B.SEEDS)):
        for mode in B.REGIMES:
            jobs["policy",f"{mode}_{slot}"]=(slot,mode)
    for mode,name in predict.settings():
        for k in B.ANALYTIC:jobs["classical",f"{mode}_{name}_{k}"]=(mode,name,k)
    return jobs

def total():
    n=6+len(nominate.selection())
    for (stage,key),task in inventory().items():
        n+=2 if stage=="classical" else 3
        if stage=="main"and B.dense(task[3]):n+=2
    return n

def identity(root,stage,key,task,tr,source):
    f=root/f"pred/{stage}/{key}.npz"
    d=read(f)
    r=doc(f.with_suffix(".json"))
    if r["prediction"]!=pack.get_digest(f):raise ValueError("modified prediction")
    n=B.QUERY_N
    if any(not np.isfinite(a).all()for a in d.values()):raise ValueError("nonfinite")
    if stage!="classical":
        if "A800" not in tr["hw"]["name"] or r["train"]!=tr["sha"] or tr["slot"]!=task[0]:
            raise ValueError("training identity")
    if stage in B.STAGES:
        slot,mode,name,arm,seed=task
        check(tr,source,mode,name,arm,seed,B.FUNDING[mode])
        if tr["stage"]!=stage or tr["cal_seconds"]>B.CAL or len(tr["cal_rate"])!=16:
            raise ValueError("reader")
        if tr["cal_n"]!=min(49152//len(tr["source"]),min(tr["counts"]["cal"]))*len(tr["source"]):
            raise ValueError("calibration count")
        if (r["slot"],r["mode"],r["layout"],r["arm"],r["seed"])!=task:raise ValueError("identity")
        if stage=="main":
            from . import uncertainty as U
            extra=d.pop("equivalent")
            from . import separation
            if arm in separation.subset():
                a=d.pop("patch")
                if a.shape!=(len(U.PANELS)*U.SIZE,4,16):raise ValueError("patch")
                np.testing.assert_allclose(a[:,0].sum(-1)*.25,extra[:,0],rtol=1.e-5,atol=1.e-7)
                if not np.array_equal(a[:,3,0],extra[:,1]):raise ValueError("modal belief")
                if a[:,2].min()<0. or a[:,2].max()>2. or a[:,3].min()<0. or a[:,3].max()>1.:
                    raise ValueError("modal value")
            if extra.shape!=(len(U.PANELS)*U.SIZE,len(U.COLUMNS))or extra[:,1].min()<0 or extra[:,1].max()>1:
                raise ValueError("witness output")
        if set(d)!={"raw","early","prob","credit","utility","soft","decision"}:
            raise ValueError("modal decision inventory")
        if any(v.shape!=(n,21 if k=="utility"else 16)for k,v in d.items()) or d["prob"].min()<0 or d["prob"].max()>1:
            raise ValueError("decision range")
        if d["soft"].min()<0 or d["soft"].max()>2 or d["utility"][:,0].any():
            raise ValueError("inadmissible")
        if not np.array_equal(credit.designs().numpy()[d["utility"].argmax(1)],d["decision"]):
            raise ValueError("action and utility disagree")
        if mode=="both"and B.dense(arm):field(root,key,tr["sha"],d["raw"],arm)
    elif stage=="policy":
        slot,mode=task
        seed=B.SEEDS[slot]+B.PILOT_OFF
        if tr["seed"]!=seed or tr["mode"]!=mode or tr["actions"]!=list(B.PLANS):raise ValueError("policy")
        if (r["slot"],r["mode"])!=task or set(d)!={"value","action","proxy","legacy"}or d["legacy"].shape!=(n,2)or d["value"].shape!=(n,2):
            raise ValueError("pilot metadata")
        if d["proxy"].shape!=(n,2,16)or not np.array_equal(d["action"],d["value"].argmax(1)):
            raise ValueError("action")
        for name in B.PLANS:check(tr["records"][name],source,mode,name,"Probe",seed,B.PILOT_CAP)
    else:
        mode,name,k=task
        if (r["mode"],r["layout"],r["method"])!=task or r["arms"]!=sorted(d):raise ValueError("control")
        if set(d)!=({"SupportKRR","SupportRidge","SupportAKR"}if k=="Support"else {k}):
            raise ValueError("unregistered output")
        if any(a.shape!=(n,16)for a in d.values())or (k=="Hold"and d[k].any()):
            raise ValueError("control shape")

def field(root,key,trained,raw,arm):
    f=root/"pred"/"field"/(key+".npz")
    d=read(f)
    r=doc(f.with_suffix(".json"))
    if r!={"prediction":pack.get_digest(f),"train":trained,"key":key}:raise ValueError("field digest")
    x=d["hidden"]
    n=B.QUERY_N
    if x.shape!=(n,500)or not all(np.isfinite(v).all()for v in d.values()):raise ValueError("field")
    y=x.reshape(-1,5,10,10)[:,-1,3:7,3:7].reshape(-1,16)
    np.testing.assert_allclose(y,raw,rtol=.0005,atol=.00006)
    expected={"hidden"}
    if arm=="Flow.Joint" or arm.startswith(("Scenarios.","Fiber.","Shelter.")):
        J=4 if arm.startswith(("Scenarios.","Shelter.")) else 3
        if d["paths"].shape!=(n,J,16)or d["weights"].shape!=(n,J):raise ValueError("hypotheses")
        if d["weights"].min()<0:raise ValueError("negative posterior")
        np.testing.assert_allclose(d["weights"].sum(1),1.,atol=.00001)
        expected.update(["weights","paths"])
    if arm.startswith("Shelter."):
        if d["support"].shape!=(n,1):raise ValueError("bad hull support")
        expected.add("support")
    if arm=="Ray.Joint":
        if d["fit"].shape!=(n,3):raise ValueError("residual")
        pre,post,flag=d["fit"].T
        if (pre<0).any() or (post<0).any() or (flag!=1).any() or (post>pre*1.0002+1.e-6).any():
            raise ValueError("contraction")
        expected.add("fit")
    if arm in ("Rim.Joint","Dual.Rim"):
        if d["fit"].shape!=(n,3)or d["Off"].shape!=x.shape:raise ValueError("rim")
        pre,post,g=d["fit"].T
        if (pre<0).any()or (post<0).any()or (g<0).any()or (g>1).any():raise ValueError("trace")
        expected.update(["fit","Off"])
    if arm in ("Transfer.Joint","Dual.Transfer"):
        for option in ("Uniform","Single","Separate"):
            if d[option].shape!=x.shape:raise ValueError(option)
            expected.add(option)
    for k in B.SWITCHES.get(arm,()):
        if d[k].shape!=x.shape:raise ValueError(k)
        expected.add(k)
    if set(d)!=expected:raise ValueError("fields")

def index(root,full=False,old=None):
    paths=["supply.json","nomination.json","blind/manifest.json"]
    for name in (*B.PLANS,"pilot"):paths.append("blind/"+name+".npz")
    pilot=B.design(root,"pilot")
    for p in B.PLANS:
        if not np.array_equal(pilot,B.design(root,p)[:,:16]):raise ValueError("pilot changed")
    supplypin=pack.get_digest(root/"supply.json")
    source=doc(root/"supply.json")
    if set(source)!=set(supply.ALL):raise ValueError("archives")
    if full:
        for name,m in source.items():
            for k,digest in m["digests"].items():
                if pack.get_digest(supply.source_root(root,old,name)/"panels"/name/(k+".npy"))!=digest:raise ValueError(name)
    choice=doc(root/"nomination.json")
    development={}
    for key,pin in choice["dev"].items():
        if Path(key).name!=key:raise ValueError("development path")
        path=f"mechanism/{key}.json"
        if pack.get_digest(root/path)!=pin:raise ValueError("development identity")
        paths.append(path)
        development[key]=doc(root/path)
    expected=nominate.confirm(development,supplypin)
    expected.update(dev=choice["dev"],supply=supplypin,input=B.PIN)
    if expected!=choice:raise ValueError("invalid model selection")
    for (stage,key),task in inventory().items():
        tr=None
        if stage!="classical":
            name=f"weights/{stage}/{key}.json"
            tr=doc(root/name)
            paths.append(name)
            if tr["supply"]!=supplypin:raise ValueError("source changed")
            if full and pack.get_digest((root/name).with_suffix(".pt"))!=tr["sha"]:
                raise ValueError("snapshot "+name)
        identity(root,stage,key,task,tr,source)
        paths.extend(f"pred/{stage}/{key}."+suffix for suffix in ("npz","json"))
        if stage=="main"and B.dense(task[3]):
            paths.extend(f"pred/field/{key}."+s for s in ("npz","json"))
    actual={f.relative_to(root).as_posix()for f in (root/"pred").glob("*/*")if f.is_file()}
    if actual!={f for f in paths if f.startswith("pred/")}:raise ValueError("unregistered artifact")
    return dict(files={name:pack.get_digest(root/name)for name in paths},primary=choice["primary"],
                input=B.PIN,plans=list(B.PLANS),seeds=list(B.SEEDS))

def lock(root,old):
    open_training(root)
    data=index(root,True,old)
    data.update(programs=programs())
    write(root/"seal.json",data)
    print(pack.get_digest(root/"seal.json"),len(data["files"]),data["primary"],flush=True)

def verify(root,pin):
    path=root/"seal.json"
    if len(pin)!=64 or pack.get_digest(path)!=pin:raise ValueError("bad digest")
    record=doc(path)
    code=programs()
    for src,digest in record["programs"].items():
        if code.get(src)!=digest:raise ValueError("code mismatch "+src)
    data=index(root)
    if dict(**data,programs=record["programs"])!=record:raise ValueError("inventory changed")
    return record

if __name__=="__main__":
    if sys.argv[1]=="lock":lock(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=="verify":print("verified",verify(Path(sys.argv[2]),sys.argv[3])["primary"])
    else:raise ValueError("lock or verify")
