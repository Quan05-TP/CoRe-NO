"""Learn the value of actual increments in predictive skill using simulated truth.

All competing readers use the same per-seed frozen pilot policy. The
two-action experiment estimates value on both scalar layouts. A separate
six-action experiment gives up scalar readings to buy vector information.
The six-action proxies use exactly the intersection of simulation panels.
"""
import sys,time,json
from pathlib import Path
import numpy as np,torch
from . import formal,fit,reader,screen,pack,panels,pilots,protocol as P
from .ranges import npfile,write,sha
from .source import norm,rms

BUDGET=46.
OFF=97111

def specification(stage):
    if stage=="channel":return P.ACQUISITION,"pair","both"
    if stage in ("both","wave","flow"):return P.PLANS,"common",stage
    raise ValueError(stage)

def proxy(name):return screen.make(name,"Sym" if reader.group(name)==8 else "Thermal")

def flatten(data,split):
    # Preserve the order within solver. The first action supplies raw pilot.
    x,y=zip(*data[split])
    return torch.cat(x),torch.cat(y)

def derive(root,slot,stage):
    if (root/"labels").exists()or(root/"seal.json").exists():raise ValueError("closed")
    actions,view,mode=specification(stage)
    out=root/"weights"/"policy"
    out.mkdir(exist_ok=True,parents=True)
    seed=P.SEEDS[slot]+OFF
    log=out/f"{stage}_{slot}.json"
    file=log.with_suffix(".pt")
    if log.exists():
        if pack.get_digest(file)!=json.loads(log.read_bytes())["sha"]:raise ValueError("hash")
        return
    info={}
    estimates=[]
    weights={}
    design=None
    print("policy",slot,stage,flush=True)
    for name in actions:
        data=panels.dataset(root,name,view,mode)
        fit.seedall(seed)
        begin=time.monotonic()
        model=proxy(name).cuda()
        r,best,mid=fit.train(model,data["fit"],data["dev"],seed,"Proxy",cap=BUDGET,
            base=fit.elapsed(begin),batch=P.BATCH,formal=True,warm_lr=P.RATE,anneal=True,
            limit=200000,fixed_steps=P.FIXED)
        x,y=flatten(data,"design")
        if design is None:
            design=x[:,:P.PILOT].contiguous()
            truth=y
        elif not torch.equal(truth,y)or not torch.allclose(
            x[:,:16]-x[:,:1],design-design[:,:1],atol=3.e-6,rtol=1.e-5):
            raise ValueError("misaligned trial")
        begin=time.monotonic()
        with torch.no_grad():
            z,s=norm(x)
            estimate=fit.evaluate(model,z)*s
        r.update(survey=fit.elapsed(begin),source=formal.sources(root,name,view,mode))
        estimates.append(estimate)
        weights[name]=dict(weights=formal.tocpu(best),buffers=formal.tocpu(dict(model.named_buffers())))
        info[name]=r
        print(stage,name,seed,r["steps"],r["chosen"],round(r["dev"],4),flush=True)
        del model,data,mid,best
    begin=time.monotonic()
    pred=torch.stack(estimates,1)
    policy=pilots.fit(design,truth,pred,seed)
    with torch.no_grad():
        values=policy(design)
        gain=pilots.target(design,truth,pred)
        avg=gain.mean(0).cpu().tolist()
        hist=values.argmax(-1).bincount(minlength=len(actions)).cpu().tolist()
    elapsed=fit.elapsed(begin)
    if not torch.isfinite(values).all():raise ValueError("invalid policy")
    content=dict(proxy=weights,decision=formal.tocpu(policy.state_dict()))
    pin=formal.checkpoint(file,content)
    write(log,dict(n=len(design),records=info,seed=seed,actions=actions,sha=pin,hw=formal.device(),
          mode=mode,view=view,design_training_counts=hist,design_training_means=avg,seconds=elapsed))
    print("POLICY COMPLETE",stage,slot,round(elapsed,3),hist,flush=True)

def load(root,slot,stage,device="cuda"):
    actions,view,mode=specification(stage)
    out=root/"weights"/"policy"
    log=out/f"{stage}_{slot}.json"
    rec=json.loads(log.read_bytes())
    if rec["actions"]!=list(actions)or rec["seed"]!=P.SEEDS[slot]+OFF:raise ValueError("policy provenance")
    ck=formal.checked(log.with_suffix(".pt"),rec["sha"])
    policy=pilots.Decision(len(actions))
    policy.load_state_dict(ck["decision"])
    return policy.eval().to(device),ck["proxy"]

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for stage in sys.argv[3:]:derive(Path(sys.argv[1]),int(sys.argv[2]),stage)
