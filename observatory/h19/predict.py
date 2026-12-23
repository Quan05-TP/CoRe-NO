"""Prospective predictions on the registered anonymous queries."""
import sys,time,json
from pathlib import Path
import numpy as np,torch
from observatory.h15 import formal,fit,kernels,pack,pilots,predict as common
from observatory.h15.source import norm
from . import matrix as B,registered,stock as supply
from ..h18 import risk as credit
from ..h17 import pilot as P,bounded

def rebuild(name,arm,ck,device="cuda"):
    dummy=dict(fit=[(torch.eye(75),torch.zeros(75,16))])
    model=B.network(name,arm,dummy)
    return common.restore(model,ck,device)

def load(root,stage,key):
    f=root/"weights"/stage/(key+".json")
    rec=json.loads(f.read_bytes())
    ck=formal.checked(f.with_suffix(".pt"),rec["sha"])
    return rec,ck

def input_table(root,name,device):
    return torch.as_tensor(B.design(root,name),device=device)

def decoded(model,z,s):
    parts=[]
    for val in z.split(128):
        a=model.field(val) if hasattr(model,"field")else model.decode(*model.encode(val),len(val))[2]
        parts.append(a)
    return torch.cat(parts)*s

def branch(model,z,s):
    values=[model.observed(v)for v in z.split(128)]
    p,w=[torch.cat(a) for a in zip(*values)]
    return dict(paths=p*s[:,None],weights=w)

@torch.no_grad()
def switches(model,arm,z,s):
    """Deploy weights once. Intervention forecasts are for diagnosis only."""
    from ..h18.boundary import Rim
    if arm in B.SWITCHES:
        out={}
        if model.action is not None:raise ValueError("prior intervention")
        try:
            for k in B.SWITCHES[arm]:
                model.action=k
                out[k]=decoded(model,z,s)
        finally:
            model.action=None
        return out
    if arm not in ("Rim.Joint","Dual.Rim","Transfer.Joint","Dual.Transfer"):return {}
    mode=model.advance.kind
    if mode!="Joint":raise ValueError(mode)
    out={}
    try:
        if arm in ("Rim.Joint","Dual.Rim"):
            raw,pre,post,g=[torch.cat(t)for t in zip(*(Rim.trace(model,v)for v in z.split(128)))]
            def residual(est):
                return ((est-raw).square().mean(-1,keepdim=True).sqrt()*s)
            out["fit"]=torch.cat([residual(pre),residual(post),g],1)
            variants=("Off",)
        else:variants=("Single","Uniform","Separate")
        for option in variants:
            model.advance.kind=option
            out[option]=decoded(model,z,s)
    finally:
        model.advance.kind=mode
    return out

def neural_output(model,cal,x):
    z,s=norm(x)
    pred=fit.evaluate(model,z)*s
    a,f,sc=credit.features(model,x)
    v=credit.assess(cal,a,f,sc)
    torch.testing.assert_close(pred@credit.laws.dct().to(pred.device),a*s,rtol=1.e-4,atol=8.e-6)
    v["raw"]=pred
    return v

@torch.no_grad()
def measure(model,cal,x,fixed):
    z,s=norm(x)
    _=fit.evaluate(model,z)
    fit.elapsed(0.)
    t=time.monotonic()
    pred=fit.evaluate(model,z)*s
    elapsed=fit.elapsed(t)
    a,f,sc=credit.features(model,x)
    out=credit.assess(cal,a,f,sc)
    torch.testing.assert_close(pred@credit.laws.dct().to(pred.device),a*sc,rtol=1.e-4,atol=8.e-6)
    out["raw"]=pred
    model.load_state_dict(fixed,strict=True)
    out["early"]=fit.evaluate(model,z)*s
    return out,elapsed,fit.elapsed(t)

@torch.no_grad()
def neural(root,slot,stage,device="cuda"):
    base=root/"pred"/stage
    base.mkdir(exist_ok=True,parents=True)
    for key,(j,mode,name,arm,seed)in B.jobs(stage).items():
        if j!=slot:continue
        f=base/(key+".npz")
        if common.verify_done(f):continue
        meta,ck=load(root,stage,key)
        if meta["seed"]!=seed or meta["slot"]!=slot:raise ValueError(key)
        model=rebuild(name,arm,ck,device)
        cal=credit.Claim()
        cal.load_state_dict(ck["cal"])
        cal.to(device).eval()
        x=input_table(root,name,device)
        out,cost,full=measure(model,cal,x,ck["fixed"])
        if mode=="both"and B.dense(arm):
            model.load_state_dict(ck["weights"])
            z,s=norm(x)
            y=decoded(model,z,s)
            torch.testing.assert_close(y[:,model.central],out["raw"],rtol=.0005,atol=.00006)
            # Keep the diagnostic separate to prioritize verifying the main endpoint.
            dump=root/"pred"/"field"
            dump.mkdir(exist_ok=True)
            values=dict(hidden=y)
            if arm=="Flow.Joint" or arm.startswith(("Scenarios.","Fiber.","Shelter.")):values.update(branch(model,z,s))
            if arm.startswith("Shelter."):
                values["support"]=torch.cat([model.support(u) for u in z.split(128)])*s.square()
            if arm=="Ray.Joint":
                raw=[model.decode(*model.encode(u),len(u),True) for u in z.split(128)]
                before,after=[torch.cat([item[i]for item in raw]) for i in (1,2)]
                from ..h15.source import rms
                values["fit"]=torch.cat([rms(before)*s,rms(after)*s,torch.ones_like(s)],1)
            values.update(switches(model,arm,z,s))
            common.makefile(dump/(key+".npz"),values,dict(train=meta["sha"],key=key))
        if stage=="main":
            from . import uncertainty as U
            model.load_state_dict(ck["weights"])
            from . import separation
            stress=neural_output(model,cal,U.live(name,device))
            out["equivalent"]=U.captures(stress)
            if arm in separation.subset():out["patch"]=separation.collect(stress)
        common.makefile(f,out,dict(mode=mode,layout=name,arm=arm,slot=slot,seed=seed,
                  train=meta["sha"],seconds=cost,full=full))
        del ck,model,cal
    print("PREDICT COMPLETE",stage,slot,flush=True)

@torch.no_grad()
def pilot(root,slot,device="cuda"):
    base=root/"pred"/"policy"
    base.mkdir(exist_ok=True,parents=True)
    for mode in B.REGIMES:
        key=f"{mode}_{slot}"
        f=base/(key+".npz")
        if common.verify_done(f):continue
        meta,ck=load(root,"policy",key)
        legacy=pilots.Decision(2)
        legacy.load_state_dict(ck["legacy"])
        legacy.to(device).eval()
        model=P.Pilot()
        model.load_state_dict(ck["decision"])
        model.eval().to(device)
        q=input_table(root,"pilot",device)
        _=model(q)
        fit.elapsed(0.)
        t=time.monotonic()
        value=model(q)
        action=value.argmax(1)
        dur=fit.elapsed(t)
        estimates=[]
        for name in B.PLANS:
            w=ck["proxy"][name]
            p=rebuild(name,"Probe",w,device)
            x=input_table(root,name,device)
            if not torch.equal(x[:,:16],q):raise ValueError("pilot content")
            z,s=norm(x)
            estimates.append(fit.evaluate(p,z)*s)
        out=dict(value=value,action=action,legacy=legacy(q),proxy=torch.stack(estimates,1))
        common.makefile(f,out,dict(mode=mode,slot=slot,train=meta["sha"],seconds=dur))
    print("PILOT COMPLETE",slot,flush=True)

def settings():
    return [(mode,name)for mode in B.REGIMES for name in B.PLANS]

@torch.no_grad()
def classical(root,old,slot):
    base=root/"pred"/"classical"
    base.mkdir(exist_ok=True,parents=True)
    for mode,name in settings()[slot::8]:_analytical(root,old,mode,name,base)
    print("CLASSICAL COMPLETE",slot,flush=True)

def _analytical(root,old,mode,name,base):
    data=supply.load(root,old,name,mode,dense=False)
    x=input_table(root,name,"cuda")
    for k in B.ANALYTIC:
        path=base/f"{mode}_{name}_{k}.npz"
        if common.verify_done(path):continue
        fit.elapsed(0.)
        t=time.monotonic()
        estimate=({k:bounded.predict(name,data["fit"],data["dev"],x)} if k=="BoundedAKR" else kernels.predict(name,data,x,[k]))
        dur=fit.elapsed(t)
        common.makefile(path,estimate,dict(mode=mode,layout=name,method=k,seconds=dur,
                         arms=sorted(estimate)),shape=(B.QUERY_N,16))

def run(root,old,slot,stages):
    registered.open_training(root)
    choice=json.loads((root/"nomination.json").read_bytes())
    if choice["primary"]not in B.NOMINEES or choice["input"]!=B.PIN:raise ValueError("selection")
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit.seedall(710043+slot)
        for stage in stages:
            if stage=="policy":pilot(root,slot)
            elif stage=="classical":classical(root,old,slot)
            elif stage in B.STAGES:neural(root,slot,stage)
            else:raise ValueError(stage)
        print("INFERENCE COMPLETE",slot,flush=True)

if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
