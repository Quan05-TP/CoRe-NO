"""A preselected estimator and locked, paired CPU evaluation.

A worker sees a physical training bank and a permuted pool of exterior data.
No response path occurs in this file. The independent curator verifies a
published SHA-256 of seal.json before reading any references.
"""
from pathlib import Path
from hashlib import sha256
import json,sys,time,gc,os,io,platform,math
import numpy as np
import torch
from observatory.h15.source import norm
from observatory.h15 import fit as F
from observatory.h22 import compare as C, bank as B,supply,screen,broad
from observatory.h21 import policy,exterior
from . import bench as L, target as T, origin as O,dual as D,transport,witness as J,extension as X,decide as Z

N=710
MODES=B.MODES
SOURCE=Path(__file__).resolve().parent
STOCK="d15218607ef4fb1e57614f7b186d1b568876d516e5d341918da5a3a0ba336b28"
PANEL="e037685867c2899cd1eb7bb5746f9d2bd76f609cd612ecdea8376ea436137f02"
FLOAT="390912ae5831025a72cdaea05580e226bd00bc5cefc10b0918aa296a4545b43b"
SEEDS=(176327,258323,354523,412717,526891,619631,709871,826921)
PRIMARY="ResolvePath"
CONTROL=("Hold","Trace","TraceJ0","FullAKR","BoundedAKR","Adaptive","Neighbors","Flow.Free",
         "MuteRelay","Accord","Dispatch.NoLaw","Flow.Joint","Opening.Kinetic","Passage.Fixed",
         "Arrival.Fixed","FNO","UNet","SHRED","DeepONet","Full-pace-coherent","Parent","Origin","Naked","Witness","Extend","FixedPath","RejectPath")
DENSE=tuple(t for t in L.NEURAL if t not in C.M.STD and t in
            D.RULES+O.RULES+T.RULES+transport.RULES+J.RULES+X.RULES+Z.RULES+C.LOCAL)
CLOSED=tuple(C.M.CLOSED)
JOBS=tuple(C.M.ANALYTIC)
ALL=L.NEURAL+CLOSED
LEDGER=("LOCK.md","blind.json","RESERVE.md","NOMINATION.json")


def sha(f):
    h=sha256()
    with f.open("rb") as fp:
        while True:
            b=fp.read(2**20)
            if not b:break
            h.update(b)
    return h.hexdigest()


def doc(f):
    with f.open("rb")as fp:return json.load(fp)


def save(f,data):
    f.parent.mkdir(parents=True,exist_ok=True)
    r=json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":")).encode()+b"\n"
    if f.is_file():
        if f.read_bytes()!=r:raise ValueError(("cannot overwrite",str(f)))
        return
    with f.open("xb")as h:h.write(r)


def data_inputs(folder):
    f=folder/"blind.json"
    if sha(f)!=PANEL or (SOURCE/"blind.json").read_bytes()!=f.read_bytes():
        raise ValueError("cohort")
    a=doc(f)
    if set(a)!={"n","cohort","table"}or a["n"]!=N or a["table"]!=sha(folder/"table.npz"):
        raise ValueError("pool")
    with np.load(folder/"table.npz",allow_pickle=False)as f:
        if f.files!=["x"]:raise ValueError("extra")
        u=f["x"]
    if u.shape!=(N,124) or u.dtype!="<f4"or not np.isfinite(u).all()or sha256(u.tobytes()).hexdigest()!=FLOAT:
        raise ValueError("values")
    return u


def corpus(sim,pack):
    # No need to load the unrelated simulation confirmation case pool.
    exterior.check(sim)
    f=pack/"data.json"
    if sha(f)!=STOCK:raise ValueError("pack")
    p=doc(f)
    if p["order"]!=supply.SOURCES:raise ValueError("populations")
    for k in ("fit","dev","cal"):
        for t in screen.KINDS:
            n=k+"."+t+".npy"
            if sha(pack/n)!=p["files"][n]["hash"]:raise ValueError("source changed")
    return STOCK


def programs():
    base=SOURCE.parent
    # Include the same inherited simulator and implementation files as H22.
    from observatory.h22 import frozen
    names=frozen.programs()
    for f in sorted([*SOURCE.glob("*.py"),*(SOURCE/n for n in LEDGER)]):
        if f.name.startswith("test_")or f.name.startswith("analysis_"):continue
        names[f.relative_to(base).as_posix()]=frozen.digest(f)
    return names


def layout(x,mode):
    _,idx=B.geometry(mode)
    if len(idx)!=75 or len(set(idx))!=75 or not np.array_equal(idx[:16],np.arange(16)):
        raise ValueError("receipt")
    return torch.tensor(np.array(x[:,idx],order="C",copy=True),dtype=torch.float32)


def receipt(sim,x):
    p=policy.fit(sim)
    q,adv,used,ids=policy.acquire(p,x)
    raw=np.stack([B.geometry(m)[1]for m in MODES])
    if not np.array_equal(raw[q],ids)or not np.array_equal(used,np.take_along_axis(x,ids,1)):
        raise ValueError("measurement identity")
    return dict(choice=q.tolist(),score=adv.tolist(),reads=sha256(used.tobytes()).hexdigest(),
                geometry=raw.tolist(),pilot=policy.PIN)


def inventory(sim,pack,folder):
    x=data_inputs(folder)
    a=doc(SOURCE/"NOMINATION.json")
    if (tuple(a["neural"])!=L.NEURAL or tuple(a["seeds"])!=SEEDS or tuple(a["methods"])!=ALL
        or a["selected"]!=PRIMARY or a["fixed"]!=L.FIXED or a["cap"]!=L.CAP or a["batch"]!=L.BATCH
        or tuple(a["layout"])!=MODES or a["cohort"]!=PANEL or a["stock"]!=STOCK):
        raise ValueError("roster")
    return dict(nomination=sha(SOURCE/"NOMINATION.json"),programs=programs(),stock=corpus(sim,pack),panel=PANEL,
                policy=receipt(sim,x),environment=dict(platform=platform.system(),arch=platform.machine(),
                           python=platform.python_version(),numpy=np.__version__,torch=torch.__version__))


def plan():
    # Complete analytic group runs once per array. Each training seed
    # orders methods independently and uses one array at a time.
    for key in JOBS:
        for mode in MODES:yield key,mode,0
    for i,seed in enumerate(SEEDS):
        for mode in MODES[::(-1)**i]:
            for arm in np.random.default_rng(seed+MODES.index(mode)+91).permutation(L.NEURAL):
                yield str(arm),mode,seed


def handles(root,arm,mode,seed):
    if mode not in MODES or (seed==0 and arm not in JOBS)or (
          seed!=0 and (arm not in L.NEURAL or seed not in SEEDS)):raise ValueError("unregistered")
    stem=root/("train"if seed else "closed")/(f"{seed}_{mode}_{arm}")
    return Path(str(stem)+".json"),Path(str(stem)+".npz")


def expected(arm):
    if arm in JOBS:
        if arm=="Support":return {k:(N,16)for k in CLOSED if k.startswith("Support")}
        return {arm:(N,16)}
    shapes={"timed":(N,16),"fixed":(N,16),"valid":(N,2)}
    if arm in DENSE:shapes["fields"]=(N,500)
    if arm in O.RULES+J.RULES+X.RULES+Z.RULES or arm in T.RULES and not arm.endswith("Dual"):shapes["judgement"]=(N,12)
    if arm in D.RULES or arm in T.RULES and arm.endswith("Dual"):shapes["judgement"]=(N,8)
    if arm in transport.RULES:shapes["counter"]=(N,2,16)
    if arm in Z.RULES:
        shapes["decision"]=(N,4)
        shapes["full"]=(N,500)
    if arm in X.RULES+Z.RULES:
        shapes["local"]=(N,500)
        shapes["weights"]=(N,11)
    return shapes


def verify_arrays(arm,result):
    if set(result)!=set(expected(arm)):raise ValueError((arm,"dimensions",set(result)))
    for k,size in expected(arm).items():
        v=result[k]
        if v.shape!=size or not np.isfinite(v).all()or v.dtype!="<f4":raise ValueError((k,v.shape,v.dtype))
    if arm in DENSE:
        np.testing.assert_allclose(result["fields"][:,B.CENTER],result["timed"],rtol=1.e-4,atol=1.e-6)
    if "decision"in result:
        action=result["decision"][:,:1]
        if (action<0.).any()or (action>1.).any():raise ValueError("segment")
        f=result["local"]
        np.testing.assert_allclose(result["fields"],f+action*(result["full"]-f),rtol=5.e-5,atol=.000002)
    if "weights"in result:
        np.testing.assert_allclose(result["weights"].sum(1),1.,rtol=1.e-5)
        if (result["weights"]<0.).any():raise ValueError("invalid link weights")
    if arm=="Hold"and result[arm].any():raise ValueError("hold")
    if "valid"in result and ((result["valid"][:,0]<0.).any()or (result["valid"][:,0]>1.).any()):
        raise ValueError("probability")


def verify_fit(r):
    if r["batch"]!=L.BATCH or r["cap"]!=L.CAP or r["fixed"]!=L.FIXED or r["lr"]!=L.LR:
        raise ValueError("recipe")
    steps=0
    last=0.
    for i,t,score,vector in r["checks"]:
        if (i<=steps or i%16 or not last<t<=L.CAP or len(vector)!=16 or min(vector)<0.
                or not np.isfinite(vector).all() or not np.isclose(np.mean(vector),score,rtol=1.e-10)):
            raise ValueError(("checkpoint",i,t))
        last=t
        steps=i
    best=min(r["checks"],key=lambda v:v[2])
    if (r["chosen"]!=best[0]or r["best"]!=best[2] or L.FIXED not in [t[0]for t in r["checks"]]
        or not 0<r["seconds"] or r["seconds"]<last or r["step"]<steps or r["params"]<1):
        raise ValueError("selection")


def completed(root,pin,arm,mode,seed,full=False):
    a,b=handles(root,arm,mode,seed)
    if not a.exists()and not b.exists():return False
    r=doc(a)
    if (r["arm"],r["mode"],r["seed"],r["inventory"],r["sha"])!=(arm,mode,seed,pin,sha(b)):
        raise ValueError("integrity")
    if seed:verify_fit(r)
    if full:
        with np.load(b,allow_pickle=False)as v:verify_arrays(arm,{k:v[k]for k in v.files})
    return True


def result(root,pin,r,arrays):
    a,b=handles(root,r["arm"],r["mode"],r["seed"])
    if a.exists()or b.exists():raise FileExistsError(a)
    arrays={k:np.ascontiguousarray(v,dtype="<f4")for k,v in arrays.items()}
    verify_arrays(r["arm"],arrays)
    if r["seed"]:verify_fit(r)
    b.parent.mkdir(parents=True,exist_ok=True)
    with b.open("xb")as f:np.savez_compressed(f,**arrays)
    r["sha"]=sha(b)
    r["inventory"]=pin
    save(a,r)


def prepare(root,sim,pack,folder):
    root.mkdir(parents=True,exist_ok=True)
    if list(root.iterdir()):raise ValueError("not empty")
    src=inventory(sim,pack,folder)
    save(root/"inventory.json",src)
    return sha(root/"inventory.json")


def seal(root,pin):
    a=root/"inventory.json"
    if sha(a)!=pin or doc(a)["programs"]!=programs():raise ValueError("inventory")
    files={"inventory.json":pin}
    for arm,mode,seed in plan():
        if not completed(root,pin,arm,mode,seed,True):raise ValueError(("unfinished",arm,mode,seed))
        for k in handles(root,arm,mode,seed):files[k.relative_to(root).as_posix()]=sha(k)
    all_files={p.relative_to(root).as_posix()for p in root.rglob("*")if p.is_file()}
    if all_files-{"seal.json"}!=set(files):raise ValueError("membership")
    save(root/"seal.json",dict(files=files,inventory=pin,primary=PRIMARY))
    return sha(root/"seal.json")


def inspect(root,pin):
    f=root/"seal.json"
    if sha(f)!=pin:raise ValueError("invalid seal")
    x=doc(f)
    if x["primary"]!=PRIMARY or seal(root,x["inventory"])!=pin:raise ValueError("cover")
    return doc(root/"inventory.json")
