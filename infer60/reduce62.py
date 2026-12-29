"""Score the complete feasible grid. One simulation file is never split."""
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from reach53.aperture import NAMES
from .ledger62 import (ar,table,save,thefile,RED,PANELS,TICKS,MODEL,STRATEGY,EXPANDED,TRAINED,
                      sealed,split,CHOICE,UNITS,COUNTS,GAP,PRIMARY)
from .forecast62 import inputs,frames,FIELDS
from .reduce import center,norm,cost

SELECT=("Gradient","OneSweep","NoAtom","NoAnchor","Resolve","NoRay","PointMass","AKR","Trace",
        "Boundary","SelfScale","MaskedFNO","DeepONet","OnlyLaw","OnlyBase","WithoutCheck",
        "NoRegret","NoSplit","ExactH53","Independent","OneScale","Zero")
CONTROL=("Regret","Neutral","MinUpper","Tangent","Old_Tangent","Back","Even","Old","Long")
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
    # Avoid materializing the complete 29160 x 4224 x 2 table in memory.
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


def diagnostics(context,x,tag,s,y,pick,orders,tick,earn,purchased):
    k=pick[:,0]
    ii=torch.arange(len(x),device=x.device)
    a=tag[ii,k]
    factor=s[ii,k]
    v=a[:,:len(FIELDS)]
    base,law,scale=a[:,len(FIELDS):].split([16,16,1],1)
    omega=factor*scale
    base,law=base*omega,law*omega
    pred=center(x[ii,0,k])
    hidden=center(y)
    truth=norm(hidden)
    den=truth.sum()
    risk=norm(pred-hidden)
    torch.testing.assert_close(risk,purchased[:,0,0],rtol=1.e-7,atol=1.e-30)
    old=norm(hidden-base)
    direct=norm(hidden-law)
    def rel(q):return (q.sum()/den).item()
    def avg(q):return float(q.double().mean())
    def align(u):return ((hidden*u).mean(-1)/norm(u).clamp_min(1.e-80))
    def gain(u):return rel((u-risk).relu())
    def loss(u):return rel((risk-u).relu())
    vals=dict(**context,n=len(y),error=rel(risk),signal=den.item(),
       zero=avg(truth==0),flat=avg(norm(pred)<=1.e-7*truth),
       helps=avg(risk<old),hurts=avg(risk>old),
       saves=gain(old),costs=loss(old),base=rel(old),modal=rel(direct),
       align=rel(align(pred)),base_alignment=rel(align(base)),law_alignment=rel(align(law)),
       strength=rel(norm(pred)),wrong=rel(norm(pred)*((hidden*pred).mean(1)<0)),
       versus_flat=avg(risk<truth),reversed=avg((hidden*pred).mean(1)<0))
    for j,k0 in enumerate(FIELDS):vals[k0]=avg(v[:,j])
    # Indices are loss contrasts or upper bounds, never probabilities.
    # Report post-hoc bins without choosing a threshold on these panels.
    bd=tt(orders["bound"][tick],device=x.device)
    pref=tt(orders["mean"][tick],device=x.device)
    frac=earn[:,0,:,0]
    reward=frac-frac.amin(1,True)
    total=reward.sum(1)
    normalized=reward/total[:,None].clamp_min(1.e-80)
    pred_b=bd[ii,k]
    pred_m=pref[ii,k]
    gap=reward[ii,k]
    denom=total.sum().clamp_min(1.e-80)
    obs=lambda w:(w.sum()/denom).item()
    vals.update(mean_regret=obs(pred_m*total),bound_regret=obs(pred_b*total),actual_regret=obs(gap),
         regret=rel(gap),paired_first=avg(gap==0.),all_equal=avg(total==0.),
         regret_mse=obs((pref-normalized).square().sum(1)*total),
         predicted_zero=avg(pred_b<1.e-7),additional=avg(k!=pref.argmin(1)))
    groups=[]
    for field,sample in (("bound",pred_b),("mean",pred_m),("disagreement",v[:,7]),
                         ("external",v[:,3]),("margin",v[:,13]),("amount",v[:,6])):
        partition=torch.argsort(sample,stable=True).tensor_split(5)
        for j,mask in enumerate(partition):
            amount=truth[mask].sum()
            def sub(q):
                if amount<=0:return ""
                return float(q[mask].sum()/amount)
            groups.append(dict(**context,stage=field,quintile=j,count=len(mask),weight=amount.item(),
                value=avg(sample[mask]),error=sub(risk),base=sub(old),law=sub(direct),
                helpful=avg((risk<old)[mask]),improvement=sub(old-risk),flat=sub(truth-risk),
                regret=sub(gap),regret_mass=total[mask].sum().item(),
                expected=(total[mask]*pred_m[mask]).sum().item(),observed=gap[mask].sum().item()))
    choices=[]
    for name in CONTROL:
        j=STRATEGY.index(name)
        a0=pick[:,j]
        row=dict(**context,rule=name,error=rel(frac[ii,a0]),regret=rel(reward[ii,a0]))
        for a1,plan in enumerate(NAMES):row[plan]=avg(a0==a1)
        choices.append(row)
    return vals,groups,choices


@torch.no_grad()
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
        truth=ar.load(thefile(home/"answer62a",p),reg[p]["answer"])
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
            point,bins,choices=diagnostics(ctx,x,tag,s,y,pick,orders,j,e,paid)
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
