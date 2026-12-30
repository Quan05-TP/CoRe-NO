"""Outcomes join after the prediction seal. Nothing from this module reaches a policy."""
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from .ledger66 import (ar,table,save,thefile,RED,PANELS,GAPS,TICKS,MODEL,STRATEGY,EXPANDED,
         sealed,split,UNITS,COUNTS,PRIMARY,POLICY,pick,tag,NAMES,N,LEARN)
from .forecast66 import frames,inputs,CHANNELS
from .reduce import cost,norm,center
from .reduce63 import group

FIX=[STRATEGY.index(a)for a in NAMES]
BENCH=("Gradient","OneSweep","AKR","Trace","Zero","WaveSet","NoCarrier","NoDispersion",
       "Witness","ExactH53","LawMean","NoPhysics","NoTransport","NoDelay","NoSpread",
       "NoEnergyScore","NoOrigin","MaskedFNO","DeepONet","SelfScale","ProfileMedian","NoFront",
       "NoBounds","NoKernel","NoEvidence","SlowOnly","NoCalibration","LocalOnly")
DECISIONS=LEARN+("Source","LowEnergy","MinUpper","Diameter")+NAMES


def tt(x,dtype=torch.double,device="cuda"):
    return torch.as_tensor(x,device=device,dtype=dtype)


def labels(home,reg,p):
    doc=ar.load(thefile(home/"answer66a",p),reg[p]["answer"])
    raw=doc["cluster"]
    assert np.array_equal(np.repeat(np.arange(len(reg[p]["members"])),reg[p]["members"]),raw)
    ids,groups=np.unique(raw,return_inverse=True)
    assert len(ids)==UNITS[p] and doc["y"].shape==(COUNTS[p],16)
    return doc,groups.reshape(-1)


def risks(x,y,act,group_id,n):
    b,m,a,d=x.shape
    assert (m,a,d)==(len(MODEL),N,16) and act.shape==(b,len(STRATEGY))
    assert torch.equal(act[:,FIX],torch.arange(N,device=x.device)[None].expand(b,N))
    origin=cost(y)
    e=cost(x-y[:,None,None])
    assert e.isfinite().all()
    torch.testing.assert_close(e[:,MODEL.index("Zero")],origin[:,None].expand(-1,N,2))
    onehot=torch.nn.functional.one_hot(act[:,0],N).double()
    f=e[:,0]
    selected=f.gather(1,act[:,:,None].expand(-1,-1,2))
    rand=(f*onehot.mean(0)[None,:,None]).sum(1)
    decision=torch.cat((selected,torch.stack([f.mean(1),rand,f.amin(1)],1)),1)
    raw=[]
    agg=lambda z:group(z,group_id,n)
    for part in e.split(9,1):
        raw.append(agg(part.gather(2,act[:,None,:,None].expand(-1,part.size(1),-1,2))))
    grid=torch.cat(raw,1)
    paid=e[torch.arange(b,device=x.device),:,act[:,0]]
    red=dict(grid=grid,decision=agg(decision),target=agg(origin),frequency=agg(onehot),fixed=agg(f))
    torch.testing.assert_close(red["grid"][:,0],red["decision"][:,:len(STRATEGY)])
    torch.testing.assert_close(red["grid"][:,:,0],agg(paid))
    return e,paid,red


def measures(ctx,x,truth,act,e,paid,benefit,audit,times):
    y=cost(truth)[:,0]
    n=len(y)
    a=act[:,0]
    ii=torch.arange(n,device=a.device)
    v=e[:,0,:,0]
    pred=paid[:,0,0]
    q=audit[ii,a]
    get=lambda k:q[:,CHANNELS.index(k)]
    z=benefit[:,:N]
    assert torch.equal(z.argmax(1),a)
    forecast=z[ii,a]
    hit=(pred<y).double()
    action=pred-y
    gain=y-pred
    any_gain=y-v.amin(1)
    anchor=paid[:,MODEL.index("Gradient"),0]
    val=paid[:,MODEL.index("ProfileMedian"),0]
    mag=y.sum()
    avg=lambda value:float(value.double().mean())
    ratio=lambda value:float(value.sum()/mag)
    # Work with additive magnitudes. No epsilon-skipping of inactive patches.
    proxy=get("gain")
    all_loss=torch.cat([v,y[:,None]],1)
    range_=all_loss.amax(1)-all_loss.amin(1)
    true_pos=gain.relu()
    true_neg=action.relu()
    baseline=forecast>0
    paid_go=get("risk")>.5
    both=baseline&paid_go
    post_flat=get("outside")>=.50
    whole=x[ii,0,a]
    direction=center(whole)
    signed=(direction*center(truth)).mean(-1)
    cos=signed/(norm(direction)*y).clamp_min(1.e-100)
    useful=any_gain>0
    false_win=pred>y
    info=dict(**ctx,n=n,units=float(mag),zero=int((y==0.).sum()),
          error=ratio(pred),base=ratio(anchor),profile=ratio(val),
          improvement=ratio((anchor-pred).relu()),damage=ratio((pred-anchor).relu()),
          positive=ratio(true_pos),negative=ratio(true_neg),windows_with_gain=avg(hit),
          any_better=avg(useful),unavoidable=ratio(v.amin(1)),fixed=ratio(v.sum(0).amin().reshape(1)),
          best_or_flat=ratio(torch.minimum(y,v.amin(1))),pre_go=avg(baseline),
          pre_stop_error=ratio(torch.where(baseline,pred,y)),post_go=avg(paid_go),
          post_stop_error=ratio(torch.where(paid_go,pred,y)),both_go=avg(both),
          both_error=ratio(torch.where(both,pred,y)),posterior_stop=avg(post_flat),
          guard_error=ratio(torch.where(post_flat,y,pred)),hit_brier=avg((proxy-hit).square()),
          pre_bad=avg(baseline&false_win),post_bad=avg(paid_go&false_win),
          pre_missed=avg((~baseline)&useful),post_missed=avg((~paid_go)&(hit>0.)),
          average_cos=avg(cos),amplitude=ratio(norm(direction)),
          **{k:avg(get(k)) for k in CHANNELS})
    bins=[]
    for key,r,cuts in (
        ("value",forecast,[-.10,0.,.03,.1,.25]),("possible",benefit[:,-2],[.01,.10,.25,.5,.75]),
        ("cover",proxy,[.1,.25,.5,.75,.90]),("flat_mass",get("outside"),[.25,.50,.75,.90,1.]),
        ("profiles",get("transport"),[.01,.1,.25,.5,.75]),
        ("gate",get("from_null"),[.01,.1,.25,.5,.75])):
        bucket=torch.bucketize(r.contiguous(),r.new_tensor(cuts))
        for j in range(len(cuts)+1):
            u=bucket==j
            total=lambda val:float(val[u].sum())
            bins.append(dict(**ctx,feature=key,interval=j,count=int(u.sum()),truth=total(y),loss=total(pred),
                gradient=total(anchor),mass=total(range_),expected=total(forecast*range_),
                expected_any=total(benefit[:,-2]*range_),observed_any=total(any_gain.relu()),
                expected_help=total(benefit[ii,N+a]*range_),expected_harm=total(benefit[ii,2*N+a]*range_),
                help=total(true_pos),harm=total(true_neg),wins=total(hit),predicted_hits=total(proxy)))
    plans=[]
    for k in DECISIONS:
        choice=act[:,STRATEGY.index(k)]
        f=torch.nn.functional.one_hot(choice,N).double().mean(0)
        actual=v[ii,choice]
        match=(v*f[None]).sum(1)
        plans.append(dict(**ctx,policy=k,actual=ratio(actual),matched=ratio(match),
               net=ratio(match-actual),win=ratio((match-actual).relu()),loss=ratio((actual-match).relu()),
               optimal=avg(actual==v.amin(1)),**{key:float(f[j])for j,key in enumerate(NAMES)}))
    strata=[]
    for t in np.unique(times):
        mask=tt(times==t,torch.bool,x.device)
        for method in (PRIMARY,*BENCH):
            loss=paid[mask,MODEL.index(method)].sum(0)
            strata.append(dict(**ctx,end=int(t),n=int(mask.sum()),model=method,target=float(y[mask].sum()),
                   error=float(loss[0]),full_target=float(norm(truth[mask]).sum()),full_error=float(loss[1])))
    return info,bins,plans,strata

@torch.no_grad()
def run(home,dst,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    doc,lock=sealed(home,key)
    reg=split(home)
    files={}
    folder=dst/str(slot)
    records={k:[]for k in ("diagnostics","bins","plans","strata")}
    for p in PANELS:
        truth,idx=labels(home,reg,p)
        y=tt(truth["y"])
        assert torch.isfinite(y).all()and(cost(y).sum(0)>0).all()
        for g in GAPS:
            id_=tag(g,p)
            _,scale=inputs(home,p,g,reg)
            assert ar.sha(scale.tobytes())==doc["units"][id_]
            s=tt(scale)
            for t in TICKS:
                orders=pick(home,lock,slot,t,g,p)
                selection=tt(orders["picks"],torch.long)
                raw,q=frames(home,p,g,slot,t,doc)
                x=tt(np.stack([raw[k]for k in MODEL],1))*s[:,None]
                e,paid,block=risks(x,y,selection,idx,UNITS[p])
                ctx=dict(clock=t,gap=g,panel=p,slot=slot)
                info,bins,plans,strata=measures(ctx,x,y,selection,e,paid,
                                   tt(orders["benefit"]),tt(q),truth["time"])
                for f,rows in zip(records,([info],bins,plans,strata)):records[f].extend(rows)
                files[t+id_]=save(thefile(folder,t+id_),**{k:v.cpu().numpy()for k,v in block.items()})
                del x,e,paid,block,raw,q
                print("complete",slot,t,g,p,flush=True)
    extra={}
    for f,rows in records.items():
        path=folder/(f+".csv")
        table(path,rows)
        extra[f]=ar.stamp(path)
    ar.put(folder/"proof.json",dict(seal=key,slot=slot,files=files,extras=extra))
    print("end",slot,flush=True)


def load(home,slot,t,g,p,key):
    folder=home/RED/str(slot)
    q=ar.get(folder/"proof.json")
    assert q["slot"]==slot and q["seal"]==key
    k=t+tag(g,p)
    return ar.load(thefile(folder,k),q["files"][k])


if __name__=="__main__":
    job,i,root,key=sys.argv[1:]
    assert job==RED
    run(Path(root),Path(job),int(i),key)
