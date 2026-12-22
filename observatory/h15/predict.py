"""Issue blind predictions in immutable, per-layout files.

Only a 75-vector and its public layout reach any point reader. The pilot
policies make independent decisions before any counterfactual evaluation.
No test-set normalization or cross-layout combination is permitted.
"""
import json,sys,time,hashlib
from pathlib import Path
import torch,numpy as np
from . import formal,protocol as P,acquire,reader,modalcheck,fit,pack,panels,kernels
from .ranges import write,npfile,read
from .source import norm,rms

def targets(root,name,device,channel=False):
    main=P.design(root,name)
    x=main if channel else np.concatenate([main,P.design(root,name,True)])
    return torch.as_tensor(x,device=device)

def restore(model,snapshot,device="cuda",key="weights"):
    model.load_state_dict(snapshot[key],strict=True)
    buffers=dict(model.named_buffers())
    if buffers.keys()!=snapshot["buffers"].keys():raise ValueError("buffer inventory")
    for k,buf in buffers.items():
        value=snapshot["buffers"][k]
        if value.shape!=buf.shape or value.dtype!=buf.dtype:raise ValueError(k)
        buf.copy_(value)
    return model.eval().to(device)

def rebuild(name,arm,snapshot,device="cuda",key="weights"):
    # The training-only Gram matrices go into buffers that are restored
    # below. Construct an empty schema with well-conditioned dummy data.
    empty=dict(fit=[(torch.eye(75),torch.zeros(75,16))])
    model=reader.make(name,arm,empty)
    return restore(model,snapshot,device,key)

def makefile(path,fields,record,shape=None):
    arrays={}
    for k,t in fields.items():
        b=t.detach().cpu().numpy()
        if not np.isfinite(b).all()or(shape is not None and b.shape!=shape):raise ValueError((path,k,b.shape))
        arrays[k]=b
    npfile(path,**arrays)
    write(path.with_suffix(".json"),dict(**record,prediction=pack.get_digest(path)))
    print(path.stem,"saved",flush=True)

def verify_done(path):
    meta=path.with_suffix(".json")
    if not meta.exists():return False
    d=json.loads(meta.read_bytes())
    if pack.get_digest(path)!=d["prediction"]:raise ValueError(path)
    return True

@torch.no_grad()
def actions(root,slot,device="cuda"):
    out=root/"pred"/"policy"
    out.mkdir(exist_ok=True,parents=True)
    for stage in ("both","flow","wave","channel"):
        channel=stage=="channel"
        path=out/f"{stage}_{slot}.npz"
        if verify_done(path):continue
        act,view,mode=acquire.specification(stage)
        model,snapshot=acquire.load(root,slot,stage,device)
        pilot=targets(root,"pilot",device,channel)
        fit.elapsed(0.)
        start=time.monotonic()
        values=model(pilot)
        decision=values.argmax(1)
        latency=fit.elapsed(start)
        # Only after the decision evaluate the reference outcome of each
        # action. Scoring can simulate any single-action policy per case.
        estimates=[]
        for name in act:
            proxy=restore(acquire.proxy(name),snapshot[name],device)
            x=targets(root,name,device,channel)
            if not torch.equal(pilot,x[:,:P.PILOT]):raise ValueError("pilot")
            z,s=norm(panels.normalize(x,pack.layout(name)))
            estimates.append(fit.evaluate(proxy,z)*s)
        makefile(path,dict(value=values,action=decision,proxy=torch.stack(estimates,1)),
                 dict(stage=stage,slot=slot,mode=mode,actions=act,latency=latency))
    print("ACTIONS COMPLETE",slot,flush=True)

@torch.no_grad()
def point(model,fixed,cal,x):
    z,s=norm(x)
    # Report one warmed batch pass and the end-to-end three output costs.
    _=fit.evaluate(model,z)
    fit.elapsed(0.)
    t=time.monotonic()
    raw=fit.evaluate(model,z)*s
    seconds=fit.elapsed(t)
    p,a,f,q=modalcheck.features(model,x)
    torch.testing.assert_close(raw,p*q,atol=2.e-6,rtol=4.e-5)
    cert=modalcheck.infer(cal,f,a)
    model.load_state_dict(fixed,strict=True)
    early=fit.evaluate(model,z)*s
    full=fit.elapsed(t)
    return dict(raw=raw,early=early,prob=cert["prob"],corrected=cert["corrected"]*q,
                scale=cert["scale"]*q),seconds,full

@torch.no_grad()
def neural(root,slot,stage,device="cuda"):
    source=root/"weights"/stage
    out=root/"pred"/stage
    out.mkdir(exist_ok=True,parents=True)
    for stub,(idx,mode,name,view,cap,arm,seed)in formal.listjobs(stage).items():
        if idx!=slot:continue
        path=out/(stub+".npz")
        if verify_done(path):continue
        r=json.loads((source/(stub+".json")).read_bytes())
        if (r["arm"],r["layout"],r["mode"],r["seed"],r["cap"])!=(arm,name,mode,seed,cap):
            raise ValueError("unregistered")
        if r["source"]!=formal.sources(root,name,view,mode):raise ValueError("training pool")
        ck=formal.checked(source/(stub+".pt"),r["sha"])
        m=rebuild(name,arm,ck,device)
        cal=modalcheck.Certificate()
        cal.load_state_dict(ck["cal"])
        cal.eval().to(device)
        x=targets(root,name,device)
        output,seconds,full=point(m,ck["fixed"],cal,x)
        makefile(path,output,dict(train=r["sha"],slot=slot,mode=mode,arm=arm,name=name,
                 seconds=seconds,full=full,seed=seed),shape=(769,16))
        del m,cal,ck
    print("PREDICT COMPLETE",stage,slot,flush=True)

def sets():
    return [(m,n)for m in ("both","flow","wave")for n in P.PLANS]

@torch.no_grad()
def classical(root,slot):
    if slot>=len(sets()):return
    mode,name=sets()[slot]
    out=root/"pred"/"classical"
    out.mkdir(exist_ok=True,parents=True)
    data=panels.dataset(root,name,P.VIEW,mode)
    x=targets(root,name,"cuda")
    for kind in P.ANALYTIC:
        path=out/f"{mode}_{name}_{kind}.npz"
        if verify_done(path):continue
        fit.elapsed(0.)
        t=time.monotonic()
        est=kernels.predict(name,data,x,[kind])
        seconds=fit.elapsed(t)
        makefile(path,est,dict(mode=mode,layout=name,method=kind,seconds=seconds,arms=sorted(est)),
                 shape=(769,16))
    print("CLASSICAL COMPLETE",slot,flush=True)

def run(root,slot,stages):
    if (root/"labels").exists()or(root/"answers").exists()or(root/"seal.json").exists():
        raise ValueError("closed")
    fit.seedall(12381+slot)
    for stage in stages:
        if stage=="policy":actions(root,slot)
        elif stage=="classical":classical(root,slot)
        else:neural(root,slot,stage)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
