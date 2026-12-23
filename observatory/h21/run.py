"""One device, one trial at a time. No test labels or curator imports."""
import gc,json,os,sys,time
from pathlib import Path
import torch
import numpy as np
from . import exterior as E,matches as B,policy,select as D,calibrate
from ..h20 import fit,stream as S

# Keep signed profiles and distributional diagnostics across the important controls.
FIELDS=B.ALIGNED+("Full-pace-coherent","First-pace-coherent","Full-pace-direct",
        "Shuffle-pace-coherent","Point-pace-coherent","Full-pace-fixed",
        "Full-pace-flat","Full-pace-noscale","Full-equal-coherent",
        "First-pace-direct")+B.SHELLS+("Flow.Free","Flow.Joint","Arrival.Fixed",
        "Passage.Fixed","Passage.Rigid","Dual.Transfer","Opening.Free","Opening.Kinetic")
RADIAL=("Aligned.Signed","Aligned.Radius")+B.RADII

def verified(root,pin):
    f=root/"nomination.json"
    if E.digest(f)!=pin:raise ValueError("nomination hash")
    doc=json.loads(f.read_bytes())
    first=D.nominate(doc["records"])["primary"]
    if first!=doc["primary"]:raise ValueError("nomination")
    return first

def npfile(f,values):
    if f.exists():raise FileExistsError(f)
    for k,t in values.items():
        if not np.isfinite(t).all():raise ValueError("nonfinite "+k)
    p=f.with_suffix(".stage")
    with p.open("wb")as w:np.savez(w,**values)
    p.replace(f)
    return E.digest(f)

def completed(path,pin):
    if not path.exists():return False
    rec=json.loads(path.read_bytes())
    if rec["nomination"]!=pin or rec["sha"]!=E.digest(path.with_suffix(".npz")):
        raise ValueError("resume integrity "+path.name)
    return True

def record(f,rec,data,pin):
    rec["nomination"]=pin
    rec["sha"]=npfile(f.with_suffix(".npz"),data)
    D.dump(f,rec)

def prepare(out,root,paths,pin):
    E.check(out)
    name=verified(root,pin)
    if (root/"seal.json").exists():raise ValueError("sealed")
    x=E.release(paths)
    if not (root/"policy.json").exists():
        start=time.monotonic()
        policy_fit=policy.fit(out)
        prep=time.monotonic()-start
        order,v,selected,idx=policy.acquire(policy_fit,x)
        data=dict(choice=order,gain=v,receipt=idx)
        if not np.array_equal(selected,np.take_along_axis(x,idx,axis=1)):raise ValueError("receipt")
        r=dict(pin=policy.PIN,train=prep,inference=time.monotonic()-start-prep)
        record(root/"policy.json",r,data,pin)
    if not completed(root/"policy.json",pin):raise ValueError("policy")
    return name,x

@torch.no_grad()
def dense(m,z,s,arm):
    # Use the declared observed amplitude for the common diagnostic only.
    if arm in B.ALIGNED:
        state,gain=m.encode(z)
        f=m.read(state,gain,m.rank)
        amp=gain[:,0]
    elif B.native(arm):
        x,q=m.expand(z)
        a=m.net
        rank=1 if a.method in ("First","Point")else 3
        f,amp=a.predict(x,q,rank)
    else:
        f=m.field(z)if hasattr(m,"field")else m.decode(*m.encode(z),len(z))[2]
        f=f[:,None]
        amp=torch.ones_like(s)
    return f*s[:,None],amp*s

@torch.no_grad()
def radius(m,z,s,arm):
    if arm in B.ALIGNED:
        state,_=m.encode(z)
        h,c,r=m.radial_moments(state,z)
    else:
        a,b=m.expand(z)
        h,c,r,_,_=m.net.moments(a,b)
    return h,c[...,0],r[...,0]*s

@torch.no_grad()
def aux(m,u,arm,data):
    z,s=B.F.norm(u)
    chunks=list(zip(z.split(96),s.split(96)))
    def pack(fn):
        pieces=[fn(m,t,g,arm)for t,g in chunks]
        return tuple(torch.cat(v).cpu().numpy()for v in zip(*pieces))
    if arm in FIELDS:
        f,amp=pack(dense)
        if f.shape[1]not in (1,3) or f.shape[2]!=500:raise ValueError("shape")
        c=f[:,0,400:].reshape(-1,10,10)[:,3:7,3:7].reshape(-1,16)
        np.testing.assert_allclose(c,data["pred"],atol=2.e-5,rtol=5.e-4)
        data.update(fields=f,amp=amp)
    if arm in RADIAL:
        h,c,r=pack(radius)
        data.update(h=h,c=c,r=r)

def cases():
    for i,seed in enumerate(fit.SEEDS):
        for mode in B.MODES[::-1] if i%2 else B.MODES:
            for arm in D.order(seed+B.MODES.index(mode),B.NEURAL):
                yield seed,mode,arm

def classic(root,x,out,pin):
    dest=root/"analytic"
    dest.mkdir(exist_ok=True)
    for mode in B.MODES:
        d=B.data(out,mode)
        u=B.inputs(x,mode)
        for j,key in enumerate(B.M.ANALYTIC):
            f=dest/(mode+"_"+key+".json")
            if completed(f,pin):continue
            B.F.seedall(826879+37*j)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            t=time.monotonic()
            vals=B.methods(mode,d,u,key)
            z={k:v.cpu().numpy()for k,v in vals.items()}
            rec=dict(mode=mode,arm=key,elapsed=B.F.elapsed(t))
            for t0,v in z.items():
                if v.shape!=(len(x),16):raise ValueError(t0)
                if t0=="Hold"and v.any():raise ValueError("persistence")
            record(f,rec,z,pin)
            print("kernel",mode,key,round(rec["elapsed"],3),flush=True)
        del d,u

def replica(arm,mode,d,u,seed,f,pin):
    m,best,early,r=B.train(arm,mode,d,seed)
    D.check(r,seed,mode,arm)
    t=time.monotonic()
    pred=B.forecast(m,u)
    r["inference"]=B.F.elapsed(t)
    result=dict(pred=pred.cpu().numpy())
    aux(m,u,arm,result)
    t=time.monotonic()
    a=torch.cat([x for x,y in d["cal"]])
    cal=B.forecast(m,a).cpu().numpy()
    result["cal"]=calibrate.fit(d,cal,u.cpu().numpy(),result["pred"])
    r["calibration"]=B.F.elapsed(t)
    m.load_state_dict(early)
    result["early"]=B.forecast(m,u).cpu().numpy()
    del m,best,early
    record(f,r,result,pin)
    return r["steps"],r["chosen"],r["funding"]

def execute(out,root,paths,pin,limit=None):
    nominee,x=prepare(out,root,paths,pin)
    print("nominee",nominee,flush=True)
    classic(root,x,out,pin)
    dest=root/"trial"
    dest.mkdir(exist_ok=True)
    old=None
    added=0
    for i,(seed,mode,arm)in enumerate(cases()):
        f=dest/(D.name(seed,mode,arm)+".json")
        if completed(f,pin):continue
        if mode!=old:
            d=B.data(out,mode)
            u=B.inputs(x,mode)
            old=mode
        gc.collect()
        print("fit",i+1,seed,mode,arm,flush=True)
        a,b,c=replica(arm,mode,d,u,seed,f,pin)
        print("done",i+1,a,b,round(c,3),time.strftime("%H%M%S"),flush=True)
        added+=1
        if limit and added>=limit:return
    print("finished",flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        execute(Path(sys.argv[1]),Path(sys.argv[2]),list(map(Path,sys.argv[3:6])),sys.argv[6],
                int(sys.argv[7])if len(sys.argv)>7 else None)
