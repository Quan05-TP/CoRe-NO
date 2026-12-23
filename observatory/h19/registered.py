"""Fit each registered reader on source data only, one independent replica per device."""
from pathlib import Path
import gc,time,sys,json
import torch,numpy as np
from observatory.h15 import fit,formal,kernels,pack,pilots,laws,acquire
from observatory.h15.source import norm
from observatory.h15.ranges import write
from . import stock as supply,matrix as B
from ..h18 import risk as credit
from ..h17 import pilot

def open_training(root):
    for f in ("seal.json","labels","answers","reference","response"):
        if (root/f).exists():raise ValueError("sealed or unblinded")
    return pack.get_digest(root/"supply.json")

def recorded(log,source,seed):
    if not log.exists():return False
    rec=json.loads(log.read_bytes())
    if rec["supply"]!=source or rec["seed"]!=seed:raise ValueError("different training pool")
    if pack.get_digest(log.with_suffix(".pt"))!=rec["sha"]:raise ValueError("bad checkpoint")
    return True

def optim(name,arm,data,seed,cap,mode):
    fit.seedall(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    model=B.network(name,arm,data).cuda()
    record,weights,early=B.fitone(model,data,seed,arm,mode,cap,begin)
    if early is None or record["chosen"]<=0 or max(a[1]for a in record["checks"])>cap:
        raise ValueError(("funding",name,arm,record["steps"]))
    counts={k:[len(x)for x,y in v]for k,v in data.items()if k!='aux'}
    record.update(layout=name,mode=mode,source=list(supply.sources(mode)),counts=counts,aux=B.count(mode,arm),
                  peak=torch.cuda.max_memory_allocated())
    return model,weights,early,record

def policy(root,old,slot,mode):
    source=open_training(root)
    out=root/"weights"/"policy"
    out.mkdir(exist_ok=True,parents=True)
    seed=B.SEEDS[slot]+B.PILOT_OFF
    log=out/f"{mode}_{slot}.json"
    if recorded(log,source,seed):return
    info={}
    estimates=[]
    weights={}
    design=None
    for name in B.PLANS:
        data=supply.load(root,old,name,mode)
        model,best,mid,r=optim(name,"Probe",data,seed,B.PILOT_CAP,mode)
        x,y=kernels.pooled(data["design"],100000)
        if design is None:
            design=x[:,:16].contiguous()
            truth=y
        elif not torch.equal(truth,y)or not torch.equal(x[:,:16],design):
            raise ValueError("misaligned pilot")
        fit.elapsed(0.)
        t=time.monotonic()
        with torch.no_grad():
            z,s=norm(x)
            estimates.append(fit.evaluate(model,z)*s)
        r.update(survey=fit.elapsed(t))
        weights[name]=dict(weights=formal.tocpu(best),buffers=formal.tocpu(dict(model.named_buffers())))
        info[name]=r
        print("PROXY",slot,mode,name,r["chosen"],round(r["dev"],5),flush=True)
        del model,data,mid,best
    t=time.monotonic()
    pred=torch.stack(estimates,1)
    design_model=pilot.fit(design,truth,pred,seed)
    legacy=pilots.fit(design,truth,pred,seed)
    with torch.no_grad():
        hist=design_model(design).argmax(-1).bincount(minlength=2)
        target=pilot.targets(design,truth,pred).mean(0)
    dur=fit.elapsed(t)
    ck=dict(proxy=weights,legacy=formal.tocpu(legacy.state_dict()),decision=formal.tocpu(design_model.state_dict()))
    tag=formal.checkpoint(log.with_suffix(".pt"),ck)
    write(log,dict(records=info,slot=slot,seed=seed,actions=B.PLANS,mode=mode,n=len(design),
                   supply=source,sha=tag,hw=formal.device(),design_hist=hist.tolist(),
                   design_avg=target.tolist(),seconds=dur))
    print("POLICY COMPLETE",slot,mode,round(dur,2),flush=True)

def calibrate(model,data,seed):
    x,y=kernels.pooled(data["cal"],49152)
    a,f,s=credit.features(model,x)
    cal=credit.train(a,f,y/s,seed+228007)
    v=(y/s)@laws.dct().to(x.device)
    rate=(2*a*v>a.square()).float().mean(0).tolist()
    return cal,len(x),rate

def train(root,old,slot,stage):
    source=open_training(root)
    target=root/"weights"/stage
    target.mkdir(exist_ok=True,parents=True)
    hw=formal.device()
    seed=B.SEEDS[slot]
    print("START",stage,slot,seed,hw["name"],flush=True)
    for mode,name,arms in B.tasks(slot,stage):
        data=supply.load(root,old,name,mode)
        cap=B.FUNDING[mode]
        for arm in arms:
            stub=B.key(mode,name,seed,arm)
            log=target/(stub+".json")
            if recorded(log,source,seed):continue
            model,weights,early,r=optim(name,arm,data,seed,cap,mode)
            t=time.monotonic()
            cal,n,rate=calibrate(model,data,seed)
            dur=fit.elapsed(t)
            if dur>B.CAL:raise ValueError(("calibration time exceeded",dur))
            ck=dict(weights=formal.tocpu(weights),fixed=formal.tocpu(early),
                    buffers=formal.tocpu(dict(model.named_buffers())),cal=formal.tocpu(cal.state_dict()))
            tag=formal.checkpoint(log.with_suffix(".pt"),ck)
            r.update(slot=slot,hw=hw,stage=stage,supply=source,cal_seconds=dur,cal_n=n,
                     cal_rate=rate,sha=tag)
            write(log,r)
            print(stub,r["steps"],r["chosen"],round(r["funding"],3),round(dur,3),
                  round(r["dev"],6),flush=True)
            del ck,weights,model,early,cal
            gc.collect()
    print("TRAIN COMPLETE",stage,slot,flush=True)

def run(root,old,slot,stages):
    if not 0<=slot<len(B.SEEDS):raise ValueError(slot)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit.seedall(B.SEEDS[slot])
        q=torch.eye(64,device="cuda")
        _=q@q
        torch.cuda.synchronize()
        for stage in stages:
            if stage=="policy":
                for mode in B.REGIMES:policy(root,old,slot,mode)
            else:train(root,old,slot,stage)

if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
