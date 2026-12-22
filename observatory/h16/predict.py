"""Prospective predictions on the registered anonymous queries."""
import sys,time,json
from pathlib import Path
import numpy as np,torch
from observatory.h15 import formal,fit,kernels,pack,pilots,predict as common
from observatory.h15.source import norm
from . import blind_protocol as B,decision,registered,supply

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

def neural_output(model,cal,x):
    z,s=norm(x)
    pred=fit.evaluate(model,z)*s
    a,f,sc=decision.describe(model,x)
    v=decision.readout(cal,a,f,sc)
    torch.testing.assert_close(pred,v["raw"],rtol=1.e-4,atol=8.e-6)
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
    a,f,sc=decision.describe(model,x)
    out=decision.readout(cal,a,f,sc)
    torch.testing.assert_close(pred,out["raw"],rtol=1.e-4,atol=8.e-6)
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
        cal=decision.Gain()
        cal.load_state_dict(ck["cal"])
        cal.to(device).eval()
        x=input_table(root,name,device)
        out,cost,full=measure(model,cal,x,ck["fixed"])
        common.makefile(f,out,dict(mode=mode,layout=name,arm=arm,slot=slot,seed=seed,
                  train=meta["sha"],seconds=cost,full=full),shape=(B.QUERY_N,16))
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
        model=pilots.Decision(2)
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
        out=dict(value=value,action=action,proxy=torch.stack(estimates,1))
        common.makefile(f,out,dict(mode=mode,slot=slot,train=meta["sha"],seconds=dur))
    print("PILOT COMPLETE",slot,flush=True)

def settings():
    return [(mode,name)for mode in B.REGIMES for name in B.PLANS]

@torch.no_grad()
def classical(root,slot):
    base=root/"pred"/"classical"
    base.mkdir(exist_ok=True,parents=True)
    mode,name=settings()[slot]
    data=supply.load(root,name,mode)
    x=input_table(root,name,"cuda")
    for k in B.ANALYTIC:
        path=base/f"{mode}_{name}_{k}.npz"
        if common.verify_done(path):continue
        fit.elapsed(0.)
        t=time.monotonic()
        estimate=kernels.predict(name,data,x,[k])
        dur=fit.elapsed(t)
        common.makefile(path,estimate,dict(mode=mode,layout=name,method=k,seconds=dur,
                         arms=sorted(estimate)),shape=(B.QUERY_N,16))
    print("CLASSICAL COMPLETE",slot,flush=True)

def run(root,slot,stages):
    registered.open_training(root)
    choice=json.loads((root/"nomination.json").read_bytes())
    if choice["primary"]not in B.NOMINEES or choice["input"]!=B.PIN:raise ValueError("selection")
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit.seedall(710043+slot)
        for stage in stages:
            if stage=="policy":pilot(root,slot)
            elif stage=="classical":classical(root,slot)
            elif stage in B.STAGES:neural(root,slot,stage)
            else:raise ValueError(stage)
        print("INFERENCE COMPLETE",slot,flush=True)

if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
