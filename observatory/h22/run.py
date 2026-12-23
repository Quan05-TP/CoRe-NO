"""One device, one trial at a time. No test labels or curator imports."""
import gc,json,os,sys,time
from pathlib import Path
import torch
import numpy as np
from ..h21 import exterior as E,policy,calibrate
from ..h20 import stream as S
from . import compare as B,select as D,curvature,panel,supply,frozen,shards,intervention as I

# Keep signed profiles and distributional diagnostics across the important controls.
FIELDS=B.LOCAL+B.H21+("Flow.Free","Flow.Joint","Arrival.Fixed","Passage.Fixed",
                   "Passage.Rigid","Dual.Transfer","Opening.Free","Opening.Kinetic")
RADIAL=("Aligned.Signed","Aligned.Radius")
EXTENDED=tuple(dict.fromkeys((*D.SCREEN,"NoForce","OnlyPhase","OnlyScale","FastRate",
                            "Aligned.Radius","Flow.Joint","Balance")))
POLAR=tuple(k for k in B.LOCAL if k in B.polarity.RULES)
BALANCED=tuple(k for k in B.LOCAL if k in B.balance.RULES)

ORDERED=tuple(k for k in B.LOCAL if k in B.reveals.RULES and k not in
              ("NoReveal","FinalReveal","DirectReveal"))
def verified(root,pin):
    f=root/"nomination.json"
    if E.digest(f)!=pin:raise ValueError("nomination hash")
    doc=json.loads(f.read_bytes())
    frozen.verify(root,doc)
    shards.allocation(root/"allocation.json",doc["slots"])
    nomination=D.nominate(doc["records"])
    for k,v in nomination.items():
        if doc[k]!=v:raise ValueError("selection mismatch")
    first=nomination["primary"]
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

def prepare(out,root,pin):
    stock=json.loads((root/'nomination.json').read_bytes())['stock']
    supply.check(out,root.parent/'pack',stock)
    name=verified(root,pin)
    if (root/"seal.json").exists():raise ValueError("sealed")
    x=panel.release(root.parent/"blind")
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
    if arm in B.H.ALIGNED:
        state,gain=m.encode(z)
        f=m.read(state,gain,m.rank)
        amp=gain[:,0]
    elif B.H.native(arm):
        x,q=m.expand(z)
        a=m.net
        rank=1 if a.method in ("First","Point")else 3
        f,amp=a.predict(x,q,rank)
    elif isinstance(m,B.beacon.Model):
        f=m.read(z)[:,None]
        amp=torch.ones_like(s)
    else:
        f=m.field(z)if hasattr(m,"field")else m.decode(*m.encode(z),len(z))[2]
        f=f[:,None]
        amp=torch.ones_like(s)
    return f*s[:,None],amp*s

@torch.no_grad()
def radius(m,z,s,arm):
    if arm in B.H.ALIGNED:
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
    if arm in POLAR:
        rows=[]
        for t,g in chunks:
            f,odd,even,a=m.decode(t)
            rows.append(torch.cat([odd[:,m.central]*g,even[:,m.central]*g,a],1))
        data["components"]=torch.cat(rows).cpu().numpy()
    if arm in ORDERED:
        old,decision,moment=map(torch.cat,zip(*(m.early(x)for x in u.split(96))))
        data.update(old=old.cpu().numpy(),decision=decision.cpu().numpy(),moment=moment.cpu().numpy())
    if arm in RADIAL:
        h,c,r=pack(radius)
        data.update(h=h,c=c,r=r)
    if arm in BALANCED:
        values=[]
        for t,g in chunks:
            f,y,v,cost,r,unit=m.act(t)
            values.append(torch.cat([f[:,m.central]*g,v,cost,r,unit*g],1))
        data["force"]=torch.cat(values).cpu().numpy()

def cases():
    for i,seed in enumerate(B.SEEDS):
        for mode in B.MODES[::-1] if i%2 else B.MODES:
            for arm in D.order(seed+B.MODES.index(mode),B.NEURAL):
                yield seed,mode,arm

def classic(root,x,out,pin):
    dest=root/"analytic"
    dest.mkdir(exist_ok=True)
    for mode in B.MODES:
        d=supply.data(out,root.parent/"pack",mode)
        u=B.H.inputs(x,mode)
        probe=I.inputs(root.parent/"pack",mode)
        for j,key in enumerate(B.M.ANALYTIC):
            f=dest/(mode+"_"+key+".json")
            if completed(f,pin):continue
            B.F.seedall(826879+37*j)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            t=time.monotonic()
            vals=B.H.methods(mode,d,u,key)
            z={k:v.cpu().numpy()for k,v in vals.items()}
            rec=dict(mode=mode,arm=key,elapsed=B.F.elapsed(t))
            for t0,v in z.items():
                if v.shape!=(len(x),16):raise ValueError(t0)
                if t0=="Hold"and v.any():raise ValueError("persistence")
            # Refit deterministic controls with exactly the original seed.
            # Never concatenate probes to measured public queries.
            B.F.seedall(826879+37*j)
            began=time.monotonic()
            counter=B.H.methods(mode,d,probe,key)
            if set(counter)!=set(z):raise ValueError("probe controls")
            z.update({I.PREFIX+k:v.cpu().numpy() for k,v in counter.items()})
            rec["intervention"]=B.F.elapsed(began)
            record(f,rec,z,pin)
            print("kernel",mode,key,round(rec["elapsed"],3),flush=True)
        del d,u

def replica(arm,mode,d,u,probe,seed,f,pin,slot=0):
    m,best,early,r=B.train(arm,mode,d,seed)
    D.check(r,seed,mode,arm)
    r.update(slot=slot,device=torch.cuda.get_device_name(0))
    t=time.monotonic()
    pred=B.forecast(m,u)
    r["inference"]=B.F.elapsed(t)
    result=dict(pred=pred.cpu().numpy())
    t=time.monotonic()
    aux(m,u,arm,result)
    r["auxiliary"]=B.F.elapsed(t)
    t=time.monotonic()
    a=torch.cat([x for x,y in d["cal"]])
    cal=B.forecast(m,a).cpu().numpy()
    result["cal"]=calibrate.fit(d,cal,u.cpu().numpy(),result["pred"])
    if arm in EXTENDED:
        result["bound"]=curvature.fit(d,cal,u.cpu().numpy(),result["pred"])
    r["calibration"]=B.F.elapsed(t)
    t=time.monotonic()
    result["counter"]=B.forecast(m,probe).cpu().numpy()
    r["intervention"]=B.F.elapsed(t)
    m.load_state_dict(early)
    result["early"]=B.forecast(m,u).cpu().numpy()
    del m,best,early
    record(f,r,result,pin)
    return r["steps"],r["chosen"],r["funding"]

def run_part(out,root,pin,slot,count,limit=None):
    shards.validate(slot,count)
    if (root/"seal.json").exists():raise ValueError("sealed")
    doc=json.loads((root/"nomination.json").read_bytes())
    if doc["slots"]!=count or doc["runtime"]["device"]!=torch.cuda.get_device_name(0):
        raise ValueError("different hardware")
    if not completed(root/"policy.json",pin):raise ValueError("policy")
    supply.check(out,root.parent/"pack",doc['stock'])
    nominee=verified(root,pin)
    x=panel.release(root.parent/"blind")
    print("nominee",nominee,slot,count,flush=True)
    if slot==0:classic(root,x,out,pin)
    dest=root/"trial"
    dest.mkdir(exist_ok=True)
    old=None
    added=0
    for i,(seed,mode,arm)in enumerate(cases()):
        if not shards.trial(slot,count,B.SEEDS.index(seed)):continue
        f=dest/(D.name(seed,mode,arm)+".json")
        if completed(f,pin):continue
        if mode!=old:
            if old is not None:del d,u
            d=supply.data(out,root.parent/"pack",mode)
            u=B.H.inputs(x,mode)
            probe=I.inputs(root.parent/"pack",mode)
            old=mode
        gc.collect()
        print("fit",i+1,seed,mode,arm,flush=True)
        a,b,c=replica(arm,mode,d,u,probe,seed,f,pin,slot)
        print("done",i+1,a,b,round(c,3),time.strftime("%H%M%S"),flush=True)
        added+=1
        if limit and added>=limit:return
    print("finished",flush=True)

def execute(out,root,pin,limit=None):
    with shards.exclusive(root,0):
        prepare(out,root,pin)
        run_part(out,root,pin,0,1,limit)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        execute(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],
                int(sys.argv[4])if len(sys.argv)>4 else None)
