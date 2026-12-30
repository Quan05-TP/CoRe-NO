"""Forecast from one purchased layout and the pre-query exterior record."""
from pathlib import Path
import sys,torch,time
import numpy as np
from reach53.budget import configure,clock
from . import book69 as b,forecast69 as past,serve68 as old,bank68 as ridge
from .book69 import ar,design,meta,data


@torch.no_grad()
def forward(net,values,g,a,packer=b.pack):
    z,scale=packer(values,g,a)
    x=z.flatten(0,1)
    y=torch.cat([net(r) for r in x.contiguous().split(256)])
    return y.reshape(*z.shape[:2],16)*scale,z


def transport(g,a,x,y,q,z,p,models):
    """x B x 32 x 75, y B x 32 x 16. All other shapes B x J x *."""
    inputs,u=design.estimate(g,a,x,y,q,z,p)
    values={}
    conf={}
    for k in b.CORE:
        values[k],conf[k]=design.use(models[k],inputs,u,p)
    return values,conf,inputs,u


def interventions(g,a,x,y,q,z,p,models,feature,u):
    """External response pairing, amplitude, and analytic sign diagnostics."""
    odd=feature[:,-16*16:].reshape(*p.shape[:2],2,8,16).sum(2)
    mean=p.mean(-1,True)
    value={k:mean+u*odd[:,:,j]for k,j in zip(b.ANALYTIC[:6],(1,2,4,5,6,7))}
    # Direction supported by the raw joint map and both fold estimators.
    joint=odd[:,:,1]
    same=(joint[:,:,None]*odd[:,:,4:6]).mean(-1).amin(-1,True)>0
    value["SignedMediator"]=mean+torch.where(same,u*joint,data.meanfree(p))
    bad,other=design.estimate(g,a,x,y.roll(8,1),q,z,p)
    value["SwapHistory"]=design.use(models[design.HEAD],bad,other,p)[0]
    return value


def simplex(g,a,x,y,q,p,net,packer=b.pack):
    """Cross-validated nonnegative stacking with the *new* frozen anchor."""
    anchor=forward(net,x,g,a,packer)[0]
    fit=ridge.Bank(x.double(),b.layout(b.PANELS[0],g)[a])
    w,_=old.proposed(fit,y.double(),anchor.double())
    return old.response(fit,q.double(),y.double(),anchor.double(),p.double(),w)


@torch.no_grad()
def predict(g,x,y,q,networks,models,measure=True,packer=b.pack):
    assert q.ndim==4 and q.shape[-2:]==(6,75)
    values=[]
    details=[]
    costs=[]
    for a in range(6):
        # The only interaction with q before a reader call is selecting
        # its own physical coordinates. Each call supports many problems.
        v=q[:,:,a].contiguous()
        history=x[:,:,a].contiguous()
        raw={}
        duration={}
        device=x.device
        timer=lambda:clock(device) if measure else 0.
        for k,method in zip(b.SOLVERS,b.bank.MODELS):
            t=timer()
            raw[k],z=forward(networks[method],v,g,a,packer)
            duration[k]=timer()-t
        p=raw["Fit"+meta.BASE]
        t=timer()
        sol,conf,features,u=transport(g,a,history,y,v,z,p,models)
        duration["readouts"]=timer()-t
        t=timer()
        extra=interventions(g,a,history,y,v,z,p,models,features,u)
        duration["interventions"]=timer()-t
        t=timer()
        extra["SimplexFit"]=simplex(g,a,history,y,v,p,networks[meta.BASE],packer)
        duration["simplex"]=timer()-t
        assert set(extra)==set(b.ANALYTIC)
        vals={**raw,**extra,**sol}
        assert set(vals)==set(b.NEW)
        matrix=torch.stack([vals[k].double()for k in b.NEW],2)
        assert torch.isfinite(matrix).all()
        aux=torch.cat((conf[design.HEAD],u,features[:,22:53].reshape(*p.shape[:2],31)),2)
        assert torch.isfinite(aux).all()
        values.append(matrix)
        details.append(aux)
        costs.append(dict(action=a,queries=v.size(0)*v.size(1),**duration))
    r=torch.stack(values,2)
    d=torch.stack(details,2)
    return dict(field=r.flatten(0,1).cpu().numpy(),audit=d.flatten(0,1).cpu().numpy()),costs


def restore(home,slot,tick,weights,device="cuda"):
    banks={}
    readers={}
    for k in b.bank.MODELS:
        banks[k],v=b.bank.get(home,slot,k,tick,device)
        assert v["file"]==weights["base/both/"+k]
    for k in b.CORE:
        readers[k],v=meta.get(home,slot,k,tick,device)
        assert v["file"]==weights["adapt/"+tick+"/"+k]
    return banks,readers


def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    lock,orig=b.locked(home,key)
    reg=b.split(home)
    w=lock["slots"][str(slot)]["weights"]
    assert w==b.hashes(b.receipts(home,slot))
    for tick in b.TICKS:
        t=clock("cuda")
        nets,heads=restore(home,slot,tick,w)
        load=clock("cuda")-t
        for p,g in b.plans():
            path=b.predfile(home,slot,tick,p,g)
            f=path.with_suffix(".json")
            d=dict(panel=p,gap=g,slot=slot,tick=tick,lock=key)
            if not f.exists():
                pilot,x,y=b.arrays(home,p,g,reg,"cuda")
                pack,scale=past.inputs(home,p,g,reg)
                q=torch.as_tensor((pack[:,:,:75]*scale).astype("f"),device="cuda")
                q=q.view(len(x),-1,6,75)
                assert (q[...,:27]==pilot[:,:,None]).all()
                values,cost=predict(g,x,y,q,nets,heads)
                check(p,values)
                sha=b.save(path,**values)
                ar.put(f,dict(d,sha=sha,cost=cost,load=load))
            rec=ar.get(f)
            assert all(rec[k]==v for k,v in d.items())and rec["sha"]==ar.stamp(path)
            print("complete",slot,tick,p,g,flush=True)
        del nets,heads
    print("end",slot,flush=True)


def check(p,z):
    n=b.COUNTS[p]
    assert set(z)=={"field","audit"} and z["field"].shape==(n,6,len(b.NEW),16)
    assert z["audit"].shape==(n,6,36)
    assert all(np.isfinite(x).all()for x in z.values())
    assert (z["audit"][:,:,4]>0.).all()
    dc=z["field"].mean(-1)
    ref=dc[:,:,b.NEW.index("Fit"+meta.BASE):b.NEW.index("Fit"+meta.BASE)+1]
    diff=dc[:,:,:len(b.CORE)]-ref
    size=np.abs(z["field"][:,:,:len(b.CORE)]).max(-1)
    assert (np.abs(diff)<=2.e-5*(np.abs(ref)+size+z["audit"][:,:,4:5])+1.e-16).all()


def seal(home,key):
    lock,old=b.locked(home,key)
    past.seal(home,lock["original"])
    legacy=ar.stamp(home/b.FORE/"sealed.json")
    table=[]
    stamp={}
    for slot in b.SLOTS:
        assert b.hashes(b.receipts(home,slot))==lock["slots"][str(slot)]["weights"]
        for tick in b.TICKS:
            for p,g in b.plans():
                path=b.predfile(home,slot,tick,p,g)
                d=ar.get(path.with_suffix(".json"))
                assert (d["panel"],d["gap"],d["slot"],d["tick"],d["lock"])==(p,g,slot,tick,key)
                check(p,ar.load(path,d["sha"]))
                stamp[f"{slot}/{tick}/{b.tag(g,p)}"]=d["sha"]
                for row in d["cost"]:
                    table.append(dict(panel=p,gap=g,slot=slot,tick=tick,load=d["load"],**row))
    assert len(table)==768 and len(stamp)==128
    log=home/b.FORECAST/"cost.csv"
    b.table(log,table)
    f=home/b.FORECAST/"seal.json"
    ar.put(f,dict(inputs=b.REGISTER,lock=key,original=legacy,timing=ar.stamp(log),fields=stamp))
    b.sealed(home,ar.stamp(f))
    print("H69 FORECAST",ar.stamp(f),"original",legacy,"cost",ar.stamp(log),flush=True)


def frames(home,slot,t,p,g,seal,orig,reg):
    f=b.predfile(home,slot,t,p,g)
    new=ar.load(f,seal["fields"][f"{slot}/{t}/{b.tag(g,p)}"])
    check(p,new)
    baseline,_=past.frames(home,p,g,slot,t,orig)
    legacy,_=past.extended(home,p,g,slot,t,orig)
    scale=past.inputs(home,p,g,reg)[1]
    static=np.stack([baseline[k]*scale for k in b.inherited.MODEL],2)
    fields=np.concatenate((new["field"],legacy,static),2)
    assert fields.shape==(b.COUNTS[p],6,len(b.READERS),16)
    assert np.isfinite(fields).all()
    return fields,new["audit"]


if __name__=="__main__":
    task,i,home,key=sys.argv[1:]
    if task=="seal":seal(Path(home),key)
    elif task==b.FORECAST:run(Path(home),int(i),key)
    elif task in (b.REF,b.FORE):
        entry=b.locked(Path(home),key)[0]
        (past.reference if task==b.REF else past.apply)(Path(home),int(i),entry["original"])
    else:raise ValueError(task)
