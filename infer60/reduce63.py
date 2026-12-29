"""Score the complete feasible grid. One simulation file is never split."""
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from reach53.aperture import NAMES
from .ledger63 import (ar,table,save,thefile,RED,PANELS,TICKS,MODEL,STRATEGY,EXPANDED,TRAINED,
                      sealed,split,CHOICE,UNITS,COUNTS,GAP,PRIMARY)
from .forecast63 import inputs,frames,FIELDS
from .reduce import center,norm,cost

from .subspace63 import READERS,RULES

SELECT=READERS[1:]+("Gradient","OneSweep","NoAnchor","Resolve","Witness","ExactH53","NoAtom",
                    "AKR","Trace","Boundary","SelfScale","MaskedFNO","DeepONet","Zero")
CONTROL=RULES+("Regret","MinUpper","Old_Tangent","Even","Back","Long","Old")
FIX=[STRATEGY.index(a)for a in NAMES]


def tt(x,dtype=torch.double,device="cuda"):
    return torch.as_tensor(x,device=device,dtype=dtype)


def group(q,idx,n):
    assert len(q)==len(idx)
    # Keep unequal file sizes intact and sum within each group.
    assert idx.ndim==1 and np.array_equal(np.unique(idx),np.arange(n))
    assert (np.diff(idx)>=0).all()
    ks=np.bincount(idx).tolist()
    if min(ks)==max(ks):return q.reshape(n,-1,*q.shape[1:]).sum(1)
    return torch.stack([u.sum(0) for u in q.split(ks)])


def risks(x,y,pick,idx,n):
    b,m,a,d=x.shape
    assert (m,a,d)==(len(MODEL),6,16)
    assert pick.shape==(b,len(STRATEGY))
    assert torch.equal(pick[:,FIX],torch.arange(6,device=x.device)[None].expand(b,6))
    subject=cost(y)
    actions=pick[:,0]
    onehot=torch.nn.functional.one_hot(actions,6).double()
    # Compute all losses from predictions made separately for each action.
    e=cost(x-y[:,None,None])
    assert torch.isfinite(e).all()
    torch.testing.assert_close(e[:,MODEL.index("Zero")],subject[:,None].expand(-1,6,2))
    f=e[:,0]
    nominal=f.gather(1,pick[:,:,None].expand(-1,-1,2))
    indep=(f*onehot.mean(0)[None,:,None]).sum(1)
    decision=torch.cat([nominal,torch.stack([f.mean(1),indep,f.amin(1)],1)],1)
    # Avoid materializing the complete 6144 x 5688 x 2 table in memory.
    output=[]
    for batch in e.split(8,1):
        costs=batch.gather(2,pick[:,None,:,None].expand(-1,batch.size(1),-1,2))
        output.append(group(costs,idx,n))
    grid=torch.cat(output,1)
    paid=e[torch.arange(b,device=x.device),:,actions]
    red=dict(grid=grid,decision=group(decision,idx,n),target=group(subject,idx,n),
             frequency=group(onehot,idx,n),fixed=group(f,idx,n))
    torch.testing.assert_close(red["grid"][:,0],red["decision"][:,:len(STRATEGY)])
    torch.testing.assert_close(red["grid"][:,:,0],group(paid,idx,n))
    return e,decision,paid,red


def diagnostics(context,x,tag,s,y,pick,orders,earn,purchased):
    """Pair confidence and decisions with realized errors, including null targets."""
    torch.testing.assert_close(purchased[:,0],cost(x[torch.arange(len(y),device=y.device),
                                  0,pick[:,0]]-y))
    n=len(y)
    ii=torch.arange(n,device=y.device)
    a=pick[:,0]
    q=tag[ii,a]
    target=cost(y)[:,0]
    mass=target.sum()
    value=purchased[:,:,0]
    base=value[:,MODEL.index("Gradient")]
    total=value[:,0]
    pred=value[:,MODEL.index("NoCarrier")]
    mono=value[:,MODEL.index("Continuation")]
    field=value[:,MODEL.index("Bare")]
    loss=earn[:,0,:,0]
    earlier=earn[:,MODEL.index("Gradient"),:,0]
    criteria=tt(orders["criteria"],device=y.device)
    assert torch.equal(criteria.argmin(2),pick[:,:len(RULES)])
    def ratio(v):return float(v.sum()/mass)
    def fraction(v):return float(v.double().mean())
    def get(k):return q[:,FIELDS.index(k)]
    assert torch.isfinite(q).all()
    residual=get("effect")*s[ii,a,0]
    carrier=get("carrier_weight")
    trust=get("change")
    assert (carrier>=0.).all() and (carrier<=1.).all() and (trust>=0.).all() and (trust<=1.).all()
    notes=dict(**context,count=n,mass=float(mass),null=int((target==0.).sum()),
        **{k:fraction(get(k)) for k in FIELDS},
        outcome=ratio(total),gradient=ratio(base),without=ratio(pred),prior=ratio(field),
        win=ratio((base-total).relu()),loss=ratio((total-base).relu()),
        covered=fraction(residual>0.),uncovered=fraction((residual>0.)&(base-pred<residual)),
        # The tolerance operates before the carrier and rounding at output.
        alias_win=ratio((pred-mono).relu()),alias_loss=ratio((mono-pred).relu()),
        bundle_win=ratio((mono-total).relu()),bundle_loss=ratio((total-mono).relu()),
        oracle=ratio(loss.amin(1)),fixed=float(loss.sum(0).amin()/mass))
    bins=[]
    for k,z in (("activation",trust),("carrier",carrier),("multi",get("bundle_weight")),("identified",get("harmonic")),
                ("lower",residual),("error",get("deletion")),("width",get("width"))):
        split=(z>0.).long() if k=="lower" else torch.bucketize(z.contiguous(),
               z.new_tensor([.01,.1,.5,.9]))
        for level in range(2 if k=="lower" else 5):
            b=split==level
            bins.append(dict(**context,feature=k,level=level,count=int(b.sum()),
                  mass=float(target[b].sum()),loss=float(total[b].sum()),
                  gradient=float(base[b].sum()),without=float(pred[b].sum()),single=float(mono[b].sum()),
                  prior=float(field[b].sum()),wins=int((base[b]>total[b]).sum())))
    choices=[]
    for k in CONTROL:
        a=pick[:,STRATEGY.index(k)]
        f=torch.nn.functional.one_hot(a,6).double().mean(0)
        actual=loss[ii,a]
        matched=(loss*f[None]).sum(1)
        choices.append(dict(**context,plan=k,actual=ratio(actual),matched=ratio(matched),
            best=ratio(loss.amin(1)),fixed=float(loss.sum(0).amin()/mass),
            gradient=ratio(earlier[ii,a]),**dict(zip(NAMES,f.cpu().tolist()))))
    return notes,bins,choices


def run(home,dst,slot,key):
    configure()
    assert torch.cuda.device_count()==1
    rec,tickets=sealed(home,key)
    reg=split(home)
    data={}
    notes=[]
    behavior=[]
    hist=[]
    strata=[]
    for p in PANELS:
        truth=ar.load(thefile(home/"answer63a",p),reg[p]["answer"])
        stamps=tickets["tickets"][str(slot)]
        orders=ar.load(thefile(home/CHOICE/str(slot),p),stamps["files"][p])
        _,units=inputs(home,p,reg)
        assert ar.sha(units.tobytes())==rec["units"][p]
        s=tt(units)
        y=tt(truth["y"])
        assert y.shape==(COUNTS[p],16) and torch.isfinite(y).all()
        target=cost(y)
        assert (target.sum(0)>0.).all()
        for j,t in enumerate(TICKS):
            pick=tt(orders["picks"][j],torch.long)
            pred,audit=frames(home,p,slot,t,rec)
            x=tt(np.stack([pred[k]for k in MODEL],1))*s[:,None]
            e,actual,paid,reduced=risks(x,y,pick,truth["cluster"],UNITS[p])
            ctx=dict(clock=t,panel=p,slot=slot)
            tag=tt(audit)
            point,bins,choices=diagnostics(ctx,x,tag,s,y,pick,orders,e,paid)
            notes.append(point)
            hist.extend(bins)
            behavior.extend(choices)
            for field in ("era","pitch","slice","window"):
                for v in np.unique(truth[field]):
                    sub=tt(truth[field]==v,torch.bool)
                    n=int(sub.sum())
                    den=target[sub].sum(0)
                    assert n>0
                    for method in (PRIMARY,*SELECT):
                        total=paid[sub,MODEL.index(method)].sum(0)
                        strata.append(dict(**ctx,field=field,value=v,count=n,method=method,
                                mass=den[0].item(),loss=total[0].item(),
                                full_mass=den[1].item(),full_loss=total[1].item()))
            doc={k:u.cpu().numpy()for k,u in reduced.items()}
            data[t+p]=save(thefile(dst/str(slot),t+p),**doc)
            del x,e,actual,paid,pred,reduced,doc,tag,audit
            print("complete",slot,p,t,flush=True)
    extras={}
    for name,rows in (("diagnostics",notes),("actions",behavior),("bins",hist),("strata",strata)):
        f=dst/str(slot)/(name+".csv")
        table(f,rows)
        extras[name]=ar.stamp(f)
    ar.put(dst/str(slot)/"proof.json",dict(seal=key,slot=slot,files=data,extras=extras))
    print("end",slot,flush=True)


if __name__=="__main__":
    job,slot,home,key=sys.argv[1:]
    assert job==RED
    run(Path(home),Path(job),int(slot),key)
