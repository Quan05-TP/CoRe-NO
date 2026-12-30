"""H69 GPU reductions and calibration. Require a signed-off prediction digest."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from . import book69 as b,response69 as readers
from .reduce import cost,norm,center
from .book69 import ar,tag,GRID,COUNTS,RUNS,READERS,ACTIONS


def truth(home,reg,p,g):
    k=tag(g,p)
    z=ar.load(home/"answer69a"/(k+".npz"),reg[k]["answer"])
    assert set(z)=={"v"} and z["v"].dtype==np.float64 and z["v"].shape==(COUNTS[p],16)
    assert np.isfinite(z["v"]).all()
    return z["v"]


def reduce(field,y,a,n,m):
    """Keep entire simulations together. No aggregation across bootstrap units."""
    q=len(y)
    assert q==n*6*m and field.shape==(q,6,len(READERS),16)
    assert a.shape==(q,len(ACTIONS))and a.dtype==torch.long
    goal=cost(y)
    err=cost(field-y[:,None,None])
    assert torch.isfinite(err).all()
    torch.testing.assert_close(err[:,:,READERS.index("OldZero")],goal[:,None].expand(-1,6,2))
    torch.testing.assert_close(err[:,:,READERS.index("OldNoHistory")],
              err[:,:,READERS.index("OldScoreField")],atol=1.e-11,rtol=1.e-8)
    # The simulation is the smallest resampling unit. One grid per norm.
    def block(x):return x.reshape(n,6*m,*x.shape[1:]).sum(1)
    parts=[]
    for z in err.split(12,2):
        parts.append(block(z.gather(1,a[:,:,None,None].expand(-1,-1,z.size(2),2))).transpose(1,2))
    grid=torch.cat(parts,1)
    selected=err[:,:,0].gather(1,a[:,:,None].expand(-1,-1,2))
    f=err[:,:,0]
    rate=torch.nn.functional.one_hot(a[:,0],6).double()
    within=rate.reshape(-1,m,6).mean(1).repeat_interleave(m,0)
    local=(f*within[:,:,None]).sum(1)
    matched=(f*rate.mean(0)[None,:,None]).sum(1)
    extras=torch.stack((f.mean(1),matched,local,f.amin(1)),1)
    decision=block(torch.cat((selected,extras),1))
    torch.testing.assert_close(grid[:,0],decision[:,:len(ACTIONS)])
    torch.testing.assert_close(grid[:,0,b.FIXED,:],block(f))
    return dict(target=block(goal),grid=grid,fixed=block(f),frequency=block(rate),
                decision=decision),err


def frac(x,y):
    return float(x/y) if float(y)>0 else ""


def calibration(prob,won,ref,err,truth,meta):
    # Mann-Whitney probability with 1/2 credit for score ties.
    rank=prob.argsort(stable=True)
    val=prob[rank]
    unique,counts=torch.unique_consecutive(val,return_counts=True)
    mid=counts.cumsum(0).double()-.5*(counts.double()-1.)
    r=torch.repeat_interleave(mid,counts)
    mask=won[rank]
    pos=mask.sum().double()
    neg=(~mask).sum().double()
    auc=frac(r[mask].sum()-.5*pos*(pos+1),pos*neg)
    bins=[]
    ids=(prob*10).long().clamp(0,9)
    ce=0.
    for i in range(10):
        sel=ids==i
        if not sel.any():continue
        freq=float(won[sel].double().mean())
        avg=float(prob[sel].mean())
        mass=int(sel.sum())
        ce+=abs(freq-avg)*mass/len(prob)
        bins.append(dict(meta,bin=i,n=mass,predicted=avg,empirical=freq,
                         cost=frac(err[sel].sum(),truth[sel].sum())))
    rows=[]
    for cov in (.1,.25,.5,.75,1.):
        top=rank[-int(len(rank)*cov):]
        rows.append(dict(meta,n=len(top),coverage=cov,accept_cost=frac(err[top].sum(),truth[top].sum()),
                gain=frac(100.*(ref[top]-err[top]).sum(),ref[top].sum()),win=float(won[top].double().mean()),
                probability=float(prob[top].mean()),auc=auc,ece=ce,brier=float((prob-won.double()).square().mean())))
    return rows,bins


def diagnostics(ctx,field,y,a,err,watch,state):
    # The same action is used when comparing signed updates to their anchor.
    i=torch.arange(len(a),device=a.device)
    act=a[:,0]
    gain=err[i,act,:,0]
    main,base=0,READERS.index("FitMeanShell")
    zero=norm(center(y))
    ours=gain[:,main]
    ref=gain[:,base]
    pred=field[i,act,main]
    frozen=field[i,act,base]
    step=center(pred-frozen)
    residual=center(y-frozen)
    den=norm(step).square()
    proj=(step*residual).mean(-1)
    alpha=torch.where(den>0.,proj/den.clamp_min(1.e-150),0.).clamp(0.,1.)
    line=norm(residual-alpha[:,None]*step)
    # Improvement over no movement, and two exact sources of excess error.
    scale=zero.sum()
    def ratio(v):return frac(v.sum(),scale)
    harm=ours-line
    same=torch.where(proj>0,harm,0.)
    flip=torch.where(proj<=0,harm,0.)
    best=err[:,:,main,0].amin(1)
    uniform=err[:,:,main,0].mean(1)
    allgain=(uniform-best).sum()
    pct=frac((uniform-ours).sum(),allgain)
    past=err[:,:,main,0].gather(1,a[:,b.FIXED]).sum(0)
    row=dict(ctx,n=len(y),flat_mass=float(scale),full_mass=float(norm(y).sum()),
            center=ratio(ours),anchor=ratio(ref),line=ratio(line),
            potential=ratio(ref-line),direction=ratio(flip),overshoot=ratio(same),
            realized=ratio(ref-ours),uniform=ratio(uniform),oracle=ratio(best),
            oracle_fraction=pct,fixed=frac(past.min(),scale),
            changes=int((den>0.).sum()),correct_direction=float((proj>0.).double().mean()),
            informative=int((zero>0.).sum()),mean_cosine=float(((step*residual).mean(1)/
                      (norm(step)*norm(residual)).clamp_min(1.e-100)).mean()))
    assert abs(float((same+flip-harm).abs().max()))<1.e-14
    probs=watch[i,act,:2].sigmoid()
    pp=state[i,act,2].sigmoid()
    out=[]
    bins=[]
    for label,prob,cost0 in (("Flat",probs[:,0],zero),("Anchor",probs[:,1],ref),("PrePurchase",pp,zero)):
        r,k=calibration(prob,ours<cost0,cost0,ours,zero,dict(ctx,reference=label))
        out.extend(r)
        bins.extend(k)
    return row,out,bins


def path(home,slot):return home/b.RED/str(slot)


def load(home,slot,t,p,g,key):
    d=path(home,slot)
    doc=ar.get(d/"proof.json")
    k=t+tag(g,p)
    assert doc["slot"]==slot and doc["seal"]==key
    return ar.load(d/(k+".npz"),doc["files"][k])


def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    seal,orig,lock,old=b.sealed(home,key)
    reg=b.split(home)
    d=path(home,slot)
    tables=dict(evidence=[],calibration=[],bins=[])
    files={}
    to=lambda v:torch.as_tensor(v,device="cuda",dtype=torch.double)
    for p,g in b.plans():
        y=to(truth(home,reg,p,g))
        for tick in b.TICKS:
            a,aux=b.purchases(home,slot,tick,p,g,lock,old)
            a=torch.tensor(a,device="cuda",dtype=torch.long)
            fields,features=readers.frames(home,slot,tick,p,g,seal,orig,reg)
            x=to(fields)
            del fields
            red,err=reduce(x,y,a,RUNS[p],len(GRID[p][2]))
            name=tick+tag(g,p)
            files[name]=b.save(d/(name+".npz"),**{k:v.cpu().numpy()for k,v in red.items()})
            ctx=dict(slot=slot,clock=tick,panel=p,gap=g)
            row,diag,bins=diagnostics(ctx,x,y,a,err,to(features),to(aux["estimate"]))
            tables["evidence"].append(row)
            tables["calibration"].extend(diag)
            tables["bins"].extend(bins)
            print("complete",slot,name,len(y),flush=True)
            del x,features,red,err
    stamps={}
    for k,rows in tables.items():
        f=d/(k+".csv")
        b.table(f,rows)
        stamps[k]=ar.stamp(f)
    ar.put(d/"proof.json",dict(slot=slot,seal=key,files=files,tables=stamps))
    print("end",slot,flush=True)


if __name__=="__main__":
    task,i,home,key=sys.argv[1:]
    assert task==b.RED
    run(Path(home),int(i),key)
