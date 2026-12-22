"""Run frozen main models at independent cutoffs. No state across windows."""
import json,sys
from pathlib import Path
import numpy as np,torch
from . import protocol as P,formal,predict,acquire,trace,fit,pack
from .source import norm
from .ranges import sha,read

def data(root,key,device="cuda"):
    d=root/"temporal"
    raw=(d/"manifest.json").read_bytes()
    if sha(raw)!=P.WINDOWS:raise ValueError("temporal manifest")
    doc=json.loads(raw)
    if doc["offsets"]!=list(range(-8,-1)):raise ValueError("offsets")
    f=d/(key+".npz")
    if pack.get_digest(f)!=doc["queries"][key]:raise ValueError("temporal hash")
    b=read(f)
    if set(b)!={"x"}:raise ValueError("temporal split")
    x=b["x"]
    if x.shape!=(673*7,16 if key=="pilot" else 75)or not np.isfinite(x).all():
        raise ValueError("temporal shape")
    return torch.as_tensor(x,device=device)

@torch.no_grad()
def trial(root,slot):
    out=root/"pred"/"temporal"
    out.mkdir(exist_ok=True,parents=True)
    seed=P.SEEDS[slot]
    pilot=data(root,"pilot")
    policy,_=acquire.load(root,slot,"both")
    act=policy(pilot).argmax(1)
    decision=out/f"actions_{slot}.npz"
    if not predict.verify_done(decision):
        predict.makefile(decision,dict(action=act),dict(slot=slot,seed=seed),shape=(673*7,))
    for i,name in enumerate(P.PLANS):
        x=data(root,name)
        if not torch.equal(pilot,x[:,:16]):raise ValueError("decision input")
        z,s=norm(x)
        if i==slot:
            file=out/f"trace_{name}.npz"
            if not predict.verify_done(file):
                rows={}
                for stable,kind in enumerate(("Trace","TraceJ0")):
                    pred=torch.cat([torch.as_tensor(trace.predict(t.cpu().numpy(),name,bool(stable)),
                            device=x.device,dtype=x.dtype)for t in z.split(512)])
                    rows[kind]=pred*s
                predict.makefile(file,rows,dict(name=name),shape=(673*7,16))
        for arm in P.REPLAY:
            stub=formal.key("both",name,seed,arm)
            file=out/(stub+".npz")
            if predict.verify_done(file):continue
            src=root/"weights"/"main"
            r=json.loads((src/(stub+".json")).read_bytes())
            ck=formal.checked(src/(stub+".pt"),r["sha"])
            m=predict.rebuild(name,arm,ck)
            raw=fit.evaluate(m,z)*s
            predict.makefile(file,dict(raw=raw),dict(train=r["sha"],slot=slot,arm=arm,name=name,seed=seed),
                              shape=(673*7,16))
    print("TEMPORAL COMPLETE",slot,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        root=Path(sys.argv[1])
        if (root/"labels").exists()or(root/"answers").exists()or (root/"seal.json").exists():
            raise ValueError("closed")
        fit.seedall(41519)
        trial(root,int(sys.argv[2]))
