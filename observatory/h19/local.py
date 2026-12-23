"""Local development only. No evaluation answers, no H17 or H18 test labels."""
import time,json,sys
from pathlib import Path
import numpy as np
import torch
from ..h15 import fit
from ..h18 import losses,optim,bench
from . import archive,pilot,stock


def mini(root,name,device="cuda",mode="both",replacement=None):
    out=dict(fit=[],dev=[],design=[],cal=[],aux={})
    for i,src in enumerate(stock.sources(mode)):
        if src in stock.ORIGINAL:
            fs=[root/"bench"/src/f"{j}.npz"for j in range(0,20480,4096)]
        else:
            # A full view and every adjacent/sibling view remain together.
            bank="rk_trial" if src=="plumes"else "cpu_trial"
            batches=2 if src=="plumes"else 4
            fs=[root/bank/src/f"s{j:02d}.{k:04d}.npz"for k in range(batches)for j in (0,2,4,7)]
        if src=="rolls"and replacement:
            fs=[root/replacement/f.name if f.name[1:3] in ("00","04") else f for f in fs]
        parts=[]
        for f in fs:
            with np.load(f)as d:
                n=len(d[name])
                arrays=[d[name],d["y"]]
                if src in stock.META:
                    sj,bk=int(f.name[1:3]),int(f.name[4:8])
                    if f.parent.name in ("pulse","pulse_regular"):
                        from . import pulse
                        pulse.check(d,sj,bk,f.parent.name=="pulse_regular")
                    else:stock.check(d,src,sj,bk,mix=False)
                    arrays.append(d["hidden"].reshape(n,500))
                parts.append(np.column_stack(arrays))
        q=torch.as_tensor(np.vstack(parts),device=device)
        if not torch.isfinite(q).all():raise ValueError(src)
        total=len(q)
        n=len(parts[0]) if src in stock.META else 1024
        for key,t in zip(("fit","dev","cal","design"),q.split((total-3*n,n,n,n))):
            out[key].append((t[:,:75].contiguous(),t[:,75:91].contiguous()))
            if key=="fit" and src in stock.META:out["aux"][i]=t[:,91:].contiguous()
    return out


def model(name,arm,data):
    if arm.startswith(("Spectral.","Shelter.","Caustic.","Fiber.","Scenarios.","Symbol.","Ray.","Meridian.","Passage.","Partition.","Section.","Shelf.","Law.","Nested.","Bridge.","Response.","Match.","Arrival.","Gate.","Exchange.")):
        from . import response
        return response.build(name,arm,data)
    return pilot.make(name,arm,data)

def dense(arm):
    return arm.startswith(("Spectral.","Shelter.","Caustic.","Fiber.","Scenarios.","Symbol.","Ray.","Meridian.","Passage.","Partition.","Section.","Shelf.","Law.","Nested.","Bridge.","Response.","Match.","Arrival.","Gate.","Exchange."))or pilot.dense(arm)


def train(d,name,arm,secs,seed,batch=360):
    fit.seedall(seed)
    torch.cuda.empty_cache()
    start=time.monotonic()
    label,_,method=arm.partition("+")
    m=model(name,label,d).cuda()
    from . import changes
    if method in ("Correction","Reversed","Forecast","Ungated"):
        m.revisions=changes.Revisions(name).cuda()
    has=dense(label)
    paired=len(d["aux"])
    n=paired*batch//len(d["fit"])if has else 0
    rows=losses.dense_rows(d,paired) if n else d["fit"]
    weighted=method in ("Tangent","Strong","Scale")
    if weighted:
        from . import units
        rows=units.attach(rows,units.precondition(m,d["fit"],method))
        def objective(model,z,y):return units.objective(model,z,y,n,n)
    else:
        def objective(model,z,y):return changes.train(model,z,y,n,n,method or "Consistency")
    rec,_,early=optim.train(m,rows,d["dev"],seed,arm,cap=secs,base=fit.elapsed(start),limit=250000,
                        batch=batch,formal=True,fixed_steps=512,anneal=True,warm_lr=.00135,
                        npaired=paired,objective=objective if n or weighted else None)
    return m,rec,early


def run(root,secs,seeds,arms,plans=stock.PLANS,mode="both"):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in plans:
            d=mini(root,name,mode=mode)
            dev=archive.load(root,name)
            for seed in seeds:
                for arm in arms:
                    m,rec,early=train(d,name,arm,secs,seed)
                    result={k:pilot.score(m,*v)for k,v in dev.items()}
                    if arm.startswith(("Scenarios.","Shelter.","Ray.","Fiber.")):
                        from . import diagnose
                        for k,v in dev.items():result[k]["evidence"]=diagnose.explore(m,*v)
                    interventions={}
                    if arm in ("Shelter.Joint","Caustic.Joint","Shelf.Joint","Shelf.Pure","Arrival.Fixed","Arrival.Joint","Section.Joint","Partition.Fixed","Partition.Joint","Passage.Fixed","Passage.Joint","Ray.Joint","Meridian.Fixed","Meridian.Joint","Symbol.Joint","Symbol.Shared","Scenarios.Joint","Scenarios.Free","Fiber.Joint"):
                        keys=["reverse","flat","separate"]
                        if arm.startswith("Shelter."):keys+=["fixed","all","mean","invert","noscale","median","shrink"]
                        if arm.startswith("Caustic."):keys+=["static","counter","independent","sharp","shuffled","equal","uniform","swap","even","constant","frozen"]
                        if arm.startswith("Section."):keys+=["static","fixed","even","shared","noflux","invert"]
                        if arm.startswith("Fiber."):keys=["blind","only","static","exact","negate","invert","equal","mean","roll"]
                        if arm.startswith("Scenarios."):keys+=["mean","switch","hard","equal","tied"]
                        if arm.startswith("Symbol."):keys+=["wave","drift","dry","misalign","frozen","shared","equal","switch"]
                        if arm.startswith("Ray."):keys+=["off","flip","wrong","uniform","frozen","linear"]
                        if arm.startswith("Meridian."):keys+=["static","magnitude"]
                        if arm.startswith("Passage."):keys+=["rigid","sharp","reset","static","counter","even"]
                        if arm.startswith("Partition."):keys+=["uniform","swap","tied","sym","noread","read"]
                        if arm.startswith("Shelf."):keys+=["direct","pure","even","still"]
                        with torch.no_grad():
                            for action in keys:
                                m.action=action
                                interventions[action]={k:bench.alignment.quality(m,*v)for k,v in dev.items()}
                            m.action=None
                    if early is None:raise ValueError("no common checkpoint")
                    m.load_state_dict(early,strict=True)
                    checkpoints={k:bench.alignment.quality(m,*v)for k,v in dev.items()}
                    selected=min(rec["checks"],key=lambda row:row[2])
                    print(json.dumps(dict(plan=name,mode=mode,seed=seed,model=arm,panels=result,
                        dev=rec["dev"],chosen=rec["chosen"],steps=rec["steps"],early=checkpoints,interventions=interventions,
                        new=selected[3][-6:],cost=rec["funding"])),flush=True)
                    del m,early
            del d
if __name__=="__main__":
    run(Path(sys.argv[1]),float(sys.argv[2]),tuple(map(int,sys.argv[3].split(","))),sys.argv[5:],mode=sys.argv[4])
