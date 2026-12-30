"""H70 readers. One 75-value layout per call, no current target or other query."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from reach53.budget import clock,configure,purge
from . import book70 as b,compare70 as old,support70 as sup
from . import serve68 as stack,response69 as replay
from .book70 import FORECAST,ar,past,ex,head,meta

K=head.K
AUDIT=4+K+head.PROBES+head.PROBES*K+1


def restore(home,slot,tick,device):
    base={k:b.bank.get(home,slot,k,tick,device)[0]for k in b.bank.MODELS}
    nets={k:meta.get(home,slot,k,tick,device)[0]for k in b.CORE}
    return base,nets


@torch.no_grad()
def read(g,a,x,y,q,models):
    """No shared scale or reference between different queries."""
    base,nets=models
    batch,t=q.shape[:2]
    trace=base[meta.BASE]
    fit,u,aux=ex.encode(g,a,x,y,q,trace)
    items=fit.flatten(0,1)
    output={}
    for k,net in nets.items():
        z=net.compute(items)
        output[k]=z[0].reshape(batch,t,16)*u
        if k==b.CORE[0]:
            _,prob,w,c,slopes=z
            certificate=torch.cat((prob,w,c,slopes.flatten(1),u.reshape(-1,1)),1)
    vertices=fit[:,:,head.D:].view(batch,t,K,16)
    candidates=vertices*u.unsqueeze(2)
    output["NumMeanShell"]=candidates[:,:,0]
    for k in b.bank.MODELS[1:]:
        output["Num"+k]=ex.packets(base[k],q,g,a)
    output["CrossIncrement"]=candidates[:,:,3]
    output["CrossPhase"]=candidates[:,:,4]
    # Screen and stack the historical library on the *same* numerical H53.
    anchor=aux[0][:,:,0].double()
    plan=b.design(g)[a]
    kernel=stack.Cached(plan,x.double(),y.double(),anchor)
    fixed=output["NumMeanShell"].double()
    output["NumStack"]=stack.response(kernel.fit,q.double(),y.double(),anchor,fixed,kernel.w)
    output["NumScreen"]=kernel.read(q.double(),fixed)
    bad,scale,_=ex.encode(g,a,x,y.roll(8,1),q,trace)
    output["DropPair"]=nets[b.CORE[0]](bad.flatten(0,1))[0].reshape(batch,t,16)*scale
    output["UniformHull"]=candidates.mean(2)
    proxy=aux[0]
    # Pick one probe on measured proxy outcomes only. Regression there
    # was strictly opposite-side fitted, including the two historical vertices.
    tests=nets[b.CORE[0]].probes@proxy
    cost=head.risk(tests-y[:,:,None]).mean(1)
    mix=nets[b.CORE[0]].probes[cost.argmin(-1)]
    output["ProxyHull"]=(mix[:,None,:,None]*candidates).sum(2)
    assert set(output)==set(b.NEW)
    v=torch.stack([output[k].double()for k in b.NEW],2)
    assert torch.isfinite(v).all()and torch.isfinite(certificate).all()
    return v.flatten(0,1),certificate


def validate(d,p):
    n=b.COUNTS[p]
    assert set(d)=={"field","audit"}
    assert d["field"].dtype==np.float64
    assert d["field"].shape==(n,6,len(b.READERS if p in b.FRESH else b.NEW),16)
    assert d["audit"].shape==(n,6,AUDIT)
    assert all(np.isfinite(v).all()for v in d.values())
    w=d["audit"][:,:,4:4+K]
    assert w.min()>=0.
    np.testing.assert_allclose(w.sum(-1),1.,atol=1.e-5)
    # Only unnormalized proposals are admissible comparison values.
    if p in b.FRESH:
        assert (d["field"][:,:,b.READERS.index("OldZero")]==0.).all()


def assemble(home,slot,t,p,g,proof,inv,prior):
    data=b.load(home,proof,slot,t,p,g)
    validate(data,p)
    out=data["field"]
    if p in past.PANELS:
        old,_=replay.frames(home,slot,t,p,g,prior[0],prior[1],inv["prior"])
        out=np.concatenate((out,old),axis=2)
    assert out.shape==(b.COUNTS[p],6,len(b.READERS),16)
    return out,data["audit"]


@torch.no_grad()
def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    lock=b.registered(home,key,b.PURCHASE)
    inv=b.identities(home)
    weights,_=b.proof(home,slot)
    assert weights==lock["slots"][str(slot)]["weights"]
    states={g:old.controls(g,"cuda")for g in b.GAPS}
    files={}
    timings=[]
    for tick in b.TICKS:
        purge()
        start=clock("cuda")
        models=restore(home,slot,tick,"cuda")
        past_models=old.prepare(home,slot,tick,weights["source"],"cuda")
        setup=clock("cuda")-start
        for p,g in reversed(b.PLANS):
            f=b.path(home,FORECAST,slot,tick,p,g)
            tag=tick+b.name(p,g)
            receipt=f.with_suffix(".json")
            if not receipt.exists():
                pil,x,y=b.pilots(home,inv,p,g,"cuda")
                q=b.paid(home,inv,p,g,pil)
                t0=clock("cuda")
                v,aux=zip(*(read(g,a,x[:,:,a],y,q[:,:,a],models)for a in range(6)))
                field=torch.stack(v,1).cpu().numpy()
                audit=torch.stack(aux,1).cpu().numpy()
                t1=clock("cuda")
                if p in b.FRESH:
                    before=old.previous(home,key,p,g,x,y,q,past_models,states[g])
                    field=np.concatenate((field,before),2)
                    del before
                t2=clock("cuda")
                data=dict(field=field,audit=audit)
                validate(data,p)
                timing=dict(slot=slot,clock=tick,panel=p,gap=g,n=len(field),setup=setup,
                            seconds=t1-t0,previous=t2-t1,reused=p in past.PANELS)
                sha=b.save(f,**data)
                ar.put(receipt,dict(slot=slot,parent=key,tag=tag,sha=sha,timing=timing))
                del data,field,audit
            z=ar.get(receipt)
            assert z["slot"]==slot and z["tag"]==tag and z["parent"]==key and ar.stamp(f)==z["sha"]
            files[tag]=z["sha"]
            timings.append(z["timing"])
            print("complete",slot,tag,round(z["timing"]["seconds"],3),
                  round(z["timing"]["previous"],3),flush=True)
        del models,past_models
    ar.put(b.folder(home,FORECAST,slot)/"proof.json",dict(slot=slot,inputs=b.inventory(),
                     weights=weights,parent=key,files=files,timing=timings))
    print("end",slot,flush=True)


def seal(home,key):
    order=b.registered(home,key,b.PURCHASE)
    past.sealed(home,b.OLD)
    inv=b.identities(home)
    refs={}
    for p,g in b.EXTRA_PLANS:
        sup.check(home,p,g)
        for a in range(6):
            d=old.control(home,p,g,a,key)
            assert ar.stamp(old.refpath(home,p,g,a))==d["sha"]
            refs[b.name(p,g)+"/"+str(a)]=d["sha"]
    slots={}
    costs=[]
    for i in b.SLOTS:
        d=ar.get(b.folder(home,FORECAST,i)/"proof.json")
        assert d["parent"]==key and d["slot"]==i and d["inputs"]==b.inventory()
        assert d["weights"]==order["slots"][str(i)]["weights"]
        assert len(d["files"])==len(d["timing"])==32
        slots[str(i)]=d
        costs.extend(d["timing"])
        for t in b.TICKS:
            for p,g in b.PLANS:
                validate(b.load(home,dict(slots=slots,stage=FORECAST),i,t,p,g),p)
        print("verified",i,flush=True)
    file=home/FORECAST/"cost.csv"
    b.table(file,costs)
    proof=home/FORECAST/"seal.json"
    ar.put(proof,dict(stage=FORECAST,inputs=b.inventory(),parent=key,actions=b.ACTIONS,
               readers=b.READERS,slots=slots,controls=refs,cost=ar.stamp(file)))
    b.registered(home,ar.stamp(proof),FORECAST)
    print("H70 FORECAST",ar.stamp(proof),"timing",ar.stamp(file),flush=True)


if __name__=="__main__":
    task,i,root,key=sys.argv[1:]
    if task=="seal":seal(Path(root),key)
    else:
        assert task==FORECAST
        run(Path(root),int(i),key)
