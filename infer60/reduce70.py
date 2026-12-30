"""GPU trajectory aggregation, diagnostics and uncertainty about signed changes."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from . import book70 as b,readout70 as readers,lock70
from .reduce import cost,norm,center
from .reduce69 import frac,calibration
from .book70 import ar,COUNTS,RUNS,READERS,ACTIONS,HOLES,STEPS
from . import hull70 as head


def tag(g,p):return b.name(p,g)


def truth(home,reg,p,g):
    v=b.arrays(home,reg,p,g,"answer").reshape(-1,16)
    assert v.dtype==np.float64 and v.shape==(COUNTS[p],16)
    return v


def reduce(field,y,a,n,m,nc):
    """Keep entire simulations together. No aggregation across bootstrap units."""
    q=len(y)
    assert q==n*nc*m and field.shape==(q,6,len(READERS),16)
    assert a.shape==(q,len(ACTIONS))and a.dtype==torch.long
    goal=cost(y)
    err=cost(field-y[:,None,None])
    assert torch.isfinite(err).all()
    torch.testing.assert_close(err[:,:,READERS.index("OldZero")],goal[:,None].expand(-1,6,2))
    torch.testing.assert_close(err[:,:,READERS.index("OldNoHistory")],
              err[:,:,READERS.index("OldScoreField")],atol=1.e-11,rtol=1.e-8)
    # The simulation is the smallest resampling unit. One grid per norm.
    def block(x):return x.reshape(n,nc*m,*x.shape[1:]).sum(1)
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


def conditional(ctx,field,y,a,err,watch,state):
    i=torch.arange(len(a),device=a.device)
    col=a[:,0]
    info=watch[i,col]
    v=field[i,col]
    # Derivative audit uses the stored candidates in physical units. The
    # separate AKR baseline rounds the normalized prediction once to f32.
    bank=torch.stack((v[:,READERS.index("NumMeanShell")],v[:,READERS.index("OldZero")],
           v[:,READERS.index("OldAKR")],v[:,READERS.index("CrossIncrement")],
           v[:,READERS.index("CrossPhase")]),1)
    k=head.K
    prob=info[:,4:4+k]
    u=info[:,-1,None]
    probes,nodes=(z.to(y)for z in head.grid())
    assert (u>0.).all()
    exact,planes=head.truth(bank/u.unsqueeze(-1),y/u,probes)
    risk=info[:,4+k:4+k+head.PROBES]
    est=info[:,4+k+head.PROBES:-1].reshape(-1,head.PROBES,k)
    # Along each line out of H53 the conditional derivative is a prediction.
    # Its sign on *one* held-out sample is an observable diagnostic.
    truth=exact[:,0:1]-planes[:,0]
    forecast=risk[:,0:1]-est[:,0]
    agreement=(torch.sign(truth[:,1:])==torch.sign(forecast[:,1:])).double()
    valid=truth[:,1:].abs()>1.e-6
    emitted=bank*prob.unsqueeze(-1)
    dev=norm(emitted.sum(1)-v[:,0]).sum()
    direct=norm(center(y)).sum()
    check=frac(dev,direct)
    # H69 analytic AKR and the vectorized implementation are measured
    # independently. Only the learned combination was used in scoring.
    w=prob.mean(0)
    selected=err[i,col,0,0]
    average=err[:,:,0,0].mean(1)
    fixed=err[:,:,0,0].mean(0).argmin()
    terms=err[:,:,0,0]-average[:,None]
    pred=state[:,:,0]
    pred=pred-pred.mean(1,True)
    chosen=terms[i,col]
    above=(terms.abs()>1.e-18)
    z=dict(ctx,active=int(valid.sum()),direction_accuracy=frac((agreement*valid).sum(),valid.sum()),
         plane_mse=float((est-planes).square().mean()),loss_mse=float((risk-exact).square().mean()),
         mixed_akr_difference=check,pick_direction=frac((((terms*pred)>0.)&above).sum(),above.sum()),
         realized_vs_mean=frac(-chosen.sum(),direct),realized_vs_fixed=frac((err[:,fixed,0,0]-selected).sum(),direct))
    for k,name in enumerate(b.ex.NAMES):z["weight_"+name]=float(w[k])
    for k,name in enumerate(b.NAMES):z["fraction_"+name]=float((col==k).double().mean())
    return z


def diagnostics(ctx,field,y,a,err,watch,state):
    # The same action is used when comparing signed updates to their anchor.
    i=torch.arange(len(a),device=a.device)
    act=a[:,0]
    gain=err[i,act,:,0]
    main,base=0,READERS.index("NumMeanShell")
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
    torch.testing.assert_close(same+flip,harm,atol=1.e-14,rtol=1.e-12)
    probs=watch[i,act,:2].sigmoid()
    pp=state[i,act,1].sigmoid()
    out=[]
    bins=[]
    for label,prob,cost0 in (("Flat",probs[:,0],zero),("Anchor",probs[:,1],ref),("PrePurchaseCombined",pp,zero)):
        if label=="PrePurchaseCombined":
            full=.8*ours+.2*err[i,act,main,1]
            base=.8*zero+.2*norm(y)
            r,k=calibration(prob,full<base,base,full,base,dict(ctx,reference=label))
        else:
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
    seal=b.registered(home,key,b.FORECAST)
    lock=b.registered(home,seal["parent"],b.PURCHASE)
    reg=b.identities(home)
    prior=b.past.sealed(home,b.OLD)
    d=path(home,slot)
    tables=dict(evidence=[],calibration=[],bins=[],direction=[])
    files={}
    to=lambda v:torch.as_tensor(v,device="cuda",dtype=torch.double)
    for p,g in b.PLANS:
        y=to(truth(home,reg,p,g))
        for tick in b.TICKS:
            aux=b.load(home,lock,slot,tick,p,g)
            lock70.check(aux,p)
            a=aux["choice"]
            a=torch.tensor(a,device="cuda",dtype=torch.long)
            fields,features=readers.assemble(home,slot,tick,p,g,seal,reg,prior)
            x=to(fields)
            del fields
            red,err=reduce(x,y,a,RUNS[p],STEPS[p],HOLES[p])
            name=tick+tag(g,p)
            files[name]=b.save(d/(name+".npz"),**{k:v.cpu().numpy()for k,v in red.items()})
            ctx=dict(slot=slot,clock=tick,panel=p,gap=g)
            row,diag,bins=diagnostics(ctx,x,y,a,err,to(features),to(aux["estimate"]))
            tables["direction"].append(conditional(ctx,x,y,a,err,to(features),to(aux["estimate"])))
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
