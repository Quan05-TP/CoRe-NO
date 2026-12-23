"""Exact coverage and validation before allowing score access."""
import json,sys
from pathlib import Path
import numpy as np
from . import compare as B,select as D,run as U,panel,frozen,shards,intervention as I
from ..h21 import exterior as E,policy
from ..h20 import stream as S

N=panel.COUNT
programs=frozen.programs

def outputs(arm):
    sizes=dict(pred=(N,16),early=(N,16),cal=(N,6),counter=I.SHAPE)
    if arm in U.FIELDS:
        many=(arm in B.H.ALIGNED and arm.split(".")[1]not in ("Ring","First","Signed","Odd")
              or arm in B.H.TARGETS and arm.split("-")[0] not in ("First","Point"))
        sizes.update(fields=(N,3 if many else 1,500),amp=(N,1))
    if arm in U.POLAR:sizes["components"]=(N,33)
    if arm in U.ORDERED:sizes.update(old=(N,2,500),decision=(N,2,12),moment=(N,2,10))
    if arm in U.RADIAL:sizes.update(h=(N,13,16),c=(N,13),r=(N,13))
    if arm in U.BALANCED:sizes["force"]=(N,24)
    if arm in U.EXTENDED:sizes["bound"]=(N,len(U.curvature.OPTIONS),len(U.curvature.COLS))
    return sizes

def arrays(f,shapes):
    with np.load(f,allow_pickle=False)as v:
        if set(v.files)!=set(shapes):raise ValueError("keys "+str(f))
        for k,size in shapes.items():
            a=v[k]
            if a.shape!=size or not np.isfinite(a).all():raise ValueError((f.name,k,a.shape))
        if "pred"in shapes:
            c=v["cal"]
            if (c[:,3]>c[:,4]+1.e-6).any()or np.abs(c[:,1]).max()>1.:raise ValueError("cal")
            if "fields"in shapes:
                a=v["fields"][:,0,400:].reshape(-1,10,10)[:,3:7,3:7].reshape(-1,16)
                np.testing.assert_allclose(a,v["pred"],atol=2.e-5,rtol=5.e-4)
        if "components" in shapes and np.abs(v["components"][:,-1]).max()>1.00001:
            raise ValueError("polarity")
        if "bound" in shapes:
            a=v["bound"]
            for i,j in [(4,6),(6,8),(8,9),(9,7),(7,5)]:
                if np.any(a[...,i]>a[...,j]+.00001):raise ValueError("moment ordering")
        if "Hold"in shapes and np.any(v["Hold"]):raise ValueError("nonzero")
        if I.PREFIX+"Hold"in shapes and np.any(v[I.PREFIX+"Hold"]):raise ValueError("probe Hold")
        if "receipt"in shapes:
            choice=v["choice"]
            if not np.array_equal(v["gain"]>0,choice):raise ValueError("routes")
            if not np.array_equal(np.stack(list(S.IDS.values()))[choice],v["receipt"]):
                raise ValueError("not same readings")

def inventory(root,pin):
    nominee=U.verified(root,pin)
    consumed={"nomination.json":pin}
    def commit(f):
        name=f.relative_to(root).as_posix()
        if name in consumed:raise ValueError(name)
        consumed[name]=E.digest(f)
    def check(file,shape):
        if not U.completed(file,pin):raise FileNotFoundError(file)
        dest=file.with_suffix(".npz")
        arrays(dest,shape)
        commit(dest)
        commit(file)
        return json.loads(file.read_bytes())
    doc=json.loads((root/"nomination.json").read_bytes())
    commit(root/"inventory.json")
    commit(root/"allocation.json")
    gpu=doc["runtime"]["device"]
    slots=doc["slots"]
    shards.validate(0,slots)
    for name,row in doc["records"].items():
        if row.get("inventory")!=doc["inventory"]:raise ValueError("fit supplied by other run")
        if row["device"]!=gpu or not shards.development(row["slot"],slots,B.XSEEDS.index(row["seed"]),
                                         B.MODES.index(row["mode"]),D.SCREEN.index(row["arm"])):
            raise ValueError("device assignment")
        p=root/"dev"/(name+".json")
        if row!=json.loads(p.read_bytes()):raise ValueError(name)
        commit(p)
    rec=check(root/"policy.json",dict(receipt=(N,75),choice=(N,),gain=(N,)))
    if rec["pin"]!=policy.PIN:raise ValueError("probe source")
    for mode in B.MODES:
        found=set()
        for method in B.M.ANALYTIC:
            f=root/"analytic"/(mode+"_"+method+".json")
            keys=("SupportAKR","SupportRidge","SupportKRR")if method=="Support"else(method,)
            dims={key:(N,16)for key in keys}
            dims.update({I.PREFIX+key:I.SHAPE for key in keys})
            row=check(f,dims)
            if row["intervention"]<0:raise ValueError("probe timing")
            if row["mode"]!=mode or row["arm"]!=method:raise ValueError("control")
            found.update(keys)
        if found!=set(B.M.CLOSED):raise ValueError(found)
    for seed,mode,arm in U.cases():
        p=root/"trial"/(D.name(seed,mode,arm)+".json")
        r=check(p,outputs(arm))
        D.check(r,seed,mode,arm)
        if r["intervention"]<0:raise ValueError("probe timing")
        if r["device"]!=gpu or not shards.trial(r["slot"],slots,B.SEEDS.index(seed)):
            raise ValueError("trial assignment")
    actual={p.relative_to(root).as_posix()for p in root.rglob("*")if p.is_file()}
    if actual-{"seal.json"}!=set(consumed):raise ValueError("extra or missing artifacts")
    return dict(nomination=pin,primary=nominee,files=consumed,programs=programs(),sim=E.SIM,
                device=gpu,slots=slots,seeds=list(B.SEEDS),panel=panel.PANEL,stock=doc['stock'],budget=B.CAP,steps=B.FIXED,n=N)

def seal(root,pin):
    f=root/"seal.json"
    if f.exists():raise FileExistsError(f)
    d=inventory(root,pin)
    D.dump(f,d)
    print("seal",E.digest(f),len(d["files"]),flush=True)

def verify(root,pin,code=True):
    f=root/"seal.json"
    if E.digest(f)!=pin:raise ValueError("not the published lock")
    d=json.loads(f.read_bytes())
    if (d["n"]!=panel.COUNT or d["panel"]!=panel.PANEL or d["steps"]!=B.FIXED
            or d["budget"]!=B.CAP):raise ValueError("protocol drift")
    if code and d["programs"]!=programs():raise ValueError("program drift")
    for key,value in d["files"].items():
        if Path(key).is_absolute()or ".."in Path(key).parts:raise ValueError(key)
        if E.digest(root/key)!=value:raise ValueError(key)
    return d

if __name__=="__main__":
    f={"seal":seal,"verify":verify}[sys.argv[1]]
    f(Path(sys.argv[2]),sys.argv[3])
