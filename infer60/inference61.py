"""Paired intervals, simultaneous gains and envelopes in the additional archive."""
import sys,itertools
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from .registry import ar,TICKS,SEEDS,SLOTS,NAMES,table,thefile,ARMS,METHODS
from .prospect import MODEL,STRATEGY,EQUATIONS,N
from .companion import sealed
from .outcome import EXPANDED,OUT,BJ,MJ
from .inference import blocks,groups as previous

VIEWS=("paid","decision","joint","back","replication","lead_grid")
SETTINGS=(("Four",EQUATIONS),("New",EQUATIONS[1:]))
ALL=tuple(a+"+"+b for a,b in itertools.product(MODEL,STRATEGY))
PRNG=619173
PER_PANEL=.00625


def names(view):
    if view in ("lead_grid","joint"):return ALL
    if view=="decision":return EXPANDED
    return MODEL


def nominees(view):
    if view=="replication":return "NoAnchor"
    if view=="lead_grid":return "NoAnchor+Back"
    return names(view)[0]


def groups(view):
    ns=names(view)
    method=nominees(view)
    other=tuple(k for k in ns if k!=method and k!="Hindsight")
    catalog=dict(Envelope=other)
    if view in ("joint","lead_grid"):
        for k in ("Gradient+Back","Resolve+Tangent","Resolve+Back","NoAnchor+Back","Boundary+MinUpper",
                  "AKR+Back","Trace+Back","NoRay+Back"):
            if k in other:catalog[k]=(k,)
        catalog["Previous"]=tuple(k for k in other if k.split("+")[0] in previous("paid")["Previous"])
        catalog["OtherRead"]=tuple(k for k in other if k.split("+")[0]!=method.split("+")[0])
        catalog["OtherPlan"]=tuple(k for k in other if k.split("+")[1]!=method.split("+")[1])
    elif view=="decision":
        catalog.update(Fixed=NAMES,Learned=METHODS,Analytic=STRATEGY[1:4]+STRATEGY[-12:])
        for k in ns[1:]:catalog[k]=(k,)
    else:
        catalog.update(Previous=previous("paid")["Previous"],
                       Established=previous("paid")["Established"])
        for k in other:catalog[k]=(k,)
    assert all(k in ns and k!=method for group in catalog.values()for k in group)
    return catalog


def weights():
    rng=np.random.default_rng(PRNG)
    seeds=blocks(8,rng)
    seeds[1:9]=8*np.eye(8)
    units=blocks(N,rng)
    return seeds/8.,units


def source(home,p,t,key):
    data=[]
    for i in SLOTS:
        root=home/OUT/str(i)
        meta=ar.get(root/"manifest.json")
        assert meta["seal"]==key
        data.append(ar.load(thefile(root,t+p),meta["files"][t+p]))
    assert all(np.array_equal(r["target"],data[0]["target"]) for r in data)
    return {k:np.stack([q[k]for q in data])for k in data[0]}


def draw(data,view,plan,device="cuda"):
    def tt(q):return torch.tensor(np.ascontiguousarray(q),device=device,dtype=torch.double)
    seed,row=map(tt,plan)
    if view=="decision":
        x=data["decision"]
        frequency=tt(data["frequency"].transpose(1,0,2).reshape(N,8*6))
        value=tt(data["fixed"].transpose(1,0,2,3).reshape(N,8*6*2))
    elif view=="paid":x=data["grid"][:,:,:,0]
    elif view in ("joint","lead_grid"):x=data["grid"].reshape(8,N,len(ALL),2)
    else:
        assert view in ("back","replication")
        x=data["grid"][:,:,:,BJ]
    m=len(names(view))
    assert x.shape==(8,N,m,2)
    den=data["target"][0]
    costs=tt(x.reshape(8*N,m*2))
    mass=tt(den)
    result=[]
    for a,b in zip(seed.split(512),row.split(512)):
        z=(a[:,:,None]*b[:,None]).reshape(len(a),-1)
        raw=(z@costs).view(len(a),m,2)
        if view=="decision":
            rates=(b@frequency).reshape(len(a),8,6)
            rates=rates/rates.sum(-1,True)
            expected=(b@value).reshape(len(a),8,6,2)
            raw[:,EXPANDED.index("Matched")]=(a[:,:,None,None]*rates[:,:,:,None]*expected).sum((1,2))
        result.append((raw/(b@mass)[:,None]).cpu().numpy())
    out=np.concatenate(result)
    assert np.isfinite(out).all()
    per=x.sum(1)/den.sum(0)
    np.testing.assert_allclose(out[0],per.mean(0),rtol=1.e-8,atol=1.e-11)
    np.testing.assert_allclose(out[1:9],per,rtol=1.e-8,atol=1.e-11)
    return out


def evaluate(view,tick,value):
    ns=names(view)
    method=nominees(view)
    focus=ns.index(method)
    assert value.shape==(len(EQUATIONS),10009,len(ns),2)
    subjects=("Four","New")+EQUATIONS
    def expand(b):
        return np.concatenate([b.mean(0,keepdims=True),b[1:].mean(0,keepdims=True),b],0)
    primary=expand(value[:,:,focus])
    ranks=[]
    refs=[]
    seeds=[]
    context=dict(clock=tick,view=view)
    for panel,x in zip(subjects,expand(value[:,0])):
        order=np.argsort(x[:,0],kind="stable")
        available=0
        for k in order:
            if ns[k]!="Hindsight":available+=1
            ranks.append(dict(**context,panel=panel,method=ns[k],
                              rank=available if ns[k]!="Hindsight" else "",
                              center=x[k,0],full=x[k,1]))
    def compare(control,z,winners):
        assert z.shape==primary.shape and (z>0.).all()
        gain=100*(1.-primary[:,:,0]/z[:,:,0])
        full=primary[:,:,1]/z[:,:,1]
        q0,q1,lo,hi=np.quantile(gain[:,9:],[.025,.975,PER_PANEL,1.-PER_PANEL],axis=1)
        f0,f1=np.quantile(full[:,9:],[.025,.975],axis=1)
        for i,p in enumerate(subjects):
            row=dict(**context,panel=p,method=method,reference=control)
            refs.append(dict(**row,best=winners[i][0],best_full=winners[i][1],
                 center=primary[i,0,0],other=z[i,0,0],gain=gain[i,0],low=q0[i],high=q1[i],
                 low_sim=lo[i],high_sim=hi[i],wins=int((gain[i,1:9]>0).sum()),
                 full=primary[i,0,1],other_full=z[i,0,1],
                 ratio=full[i,0],ratio_low=f0[i],ratio_high=f1[i]))
            if control in ("Envelope","Single","Previous","Established","Gradient","AKR","Trace","Resolve",
                           "Fixed","Matched","Learned","Analytic","NoAnchor","Back","Win","NoCheck","InnerOnly"):
                for k in SLOTS:seeds.append(dict(**row,seed=SEEDS[k],gain=gain[i,k+1],ratio=full[i,k+1]))
    for name,controls in groups(view).items():
        idx=[ns.index(k)for k in controls]
        # Accumulate the oracle over methods in blocks to cap peak RAM.
        best=np.full_like(value[:,:,0],np.inf)
        common=np.full_like(best[:2],np.inf)
        for i in range(0,len(idx),64):
            slab=np.take(value,idx[i:i+64],axis=2)
            np.minimum(best,slab.min(2),out=best)
            for j in (0,1):np.minimum(common[j],slab[j:].mean(0).min(1),out=common[j])
        point=np.take(value[:,0],idx,axis=1)
        same=[tuple(controls[k]for k in row)for row in np.argmin(expand(point),axis=1)]
        winners=same.copy()
        for j in (0,1):winners[j]=tuple("|".join(col)for col in zip(*same[2+j:]))
        compare(name,expand(best),winners)
        if name=="Envelope":
            compare("Single",np.concatenate([common,best],0),same)
    return ranks,refs,seeds


def run(home,dest,slot,key):
    configure()
    assert torch.cuda.device_count()==1
    sealed(home,key)
    tick=TICKS[slot//4]
    task=(("paid",),("decision",),("joint","lead_grid"),("back","replication"))[slot%4]
    weights_=weights()
    value=np.stack([draw(source(home,p,tick,key),task[0],weights_)for p in EQUATIONS])
    ledger={}
    for view in task:
        rows=evaluate(view,tick,value)
        for k,entries in zip(("rank","effect","seeds"),rows):
            f=dest/str(slot)/(view+"_"+k+".csv")
            table(f,entries)
            ledger[f.name]=ar.stamp(f)
        print("complete",slot,tick,view,len(rows[0]),flush=True)
    ar.put(dest/str(slot)/"proof.json",dict(seal=key,clock=tick,files=ledger))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,slot,home,key=sys.argv[1:]
    run(Path(home),Path(job),int(slot),key)
