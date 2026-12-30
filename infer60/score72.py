"""Read an immutable ledger and score all paired field/choice combinations."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from . import laws72 as p, transfer72 as tr, compare72 as b, audit69 as audit
from .compare72 import ar,SLOTS,TICKS,READERS,ACTIONS,FIXED
from .reduce import cost,norm,center
from .reduce69 import frac,calibration
from .registry import table,save
RED="reduce72a"
AUD="audit72a"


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
    torch.testing.assert_close(grid[:,0,FIXED,:],block(f))
    return dict(target=block(goal),grid=grid,fixed=block(f),frequency=block(rate),
                decision=decision),err


def diagnostics(ctx,field,y,a,err,watch,state):
    # The same action is used when comparing signed updates to their anchor.
    i=torch.arange(len(a),device=a.device)
    act=a[:,0]
    gain=err[i,act,:,0]
    main,base=0,READERS.index("OldSelfScale")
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
    past=err[:,:,main,0].gather(1,a[:,FIXED]).sum(0)
    row=dict(ctx,n=len(y),flat_mass=float(scale),full_mass=float(norm(y).sum()),
            center=ratio(ours),anchor=ratio(ref),line=ratio(line),
            potential=ratio(ref-line),direction=ratio(flip),overshoot=ratio(same),
            realized=ratio(ref-ours),uniform=ratio(uniform),oracle=ratio(best),
            oracle_fraction=pct,fixed=frac(past.min(),scale),
            changes=int((den>0.).sum()),correct_direction=float((proj>0.).double().mean()),
            informative=int((zero>0.).sum()),mean_cosine=float(((step*residual).mean(1)/
                      (norm(step)*norm(residual)).clamp_min(1.e-100)).mean()))
    torch.testing.assert_close(same+flip,harm,atol=1.e-14,rtol=1.e-12)
    probs=watch[i,act,-3:]
    out=[]
    bins=[]
    for label,prob,cost0,actual,base0 in (
        ("Flat",probs[:,0],zero,ours,zero),("Anchor",probs[:,2],ref,ours,zero),
        ("Full",probs[:,1],norm(y),err[i,act,0,1],norm(y))):
        q,k=calibration(prob,actual<cost0,cost0,actual,base0,dict(ctx,reference=label))
        out.extend(q)
        bins.extend(k)
    # Actual marginal costs of each layout are visible only to this scorer.
    loss=err[:,:,0,0]
    forecast=state[:,:,0]
    u,v=torch.triu_indices(6,6,offset=1,device=y.device)
    signs=loss[:,u]-loss[:,v]
    estimate=forecast[:,u]-forecast[:,v]
    w=signs.abs()
    right=(signs*estimate>0).double()+.5*(estimate==0).double()
    row.update(pair_accuracy=frac((right*(w>0)).sum(),(w>0).sum()),
         weighted_accuracy=frac((right*w).sum(),w.sum()),
         beats_fixed=frac((loss.sum(0).min()-ours.sum()),scale))
    for j,k in enumerate(b.b.NAMES):row["select_"+k]=float((act==j).double().mean())
    allbands=[]
    proj=torch.as_tensor(b.rd.matrices(),device=y.device,dtype=torch.double)
    for j,band in enumerate(("Level","Slope","Curvature","Fine")):
        p0=watch[i,act,24+j]
        target=norm(y@proj[j])
        actual=norm((y-pred)@proj[j])
        anchor=norm((y-frozen)@proj[j])
        ok=actual<target
        q,k=calibration(p0,ok,target,actual,target,dict(ctx,reference=band))
        out.extend(q)
        bins.extend(k)
        rec=dict(ctx,band=band,amount=float(target.sum()),center=frac(actual.sum(),target.sum()),
            reference=frac(anchor.sum(),target.sum()),gain=frac((anchor-actual).sum(),anchor.sum()),
            win=float(ok.double().mean()),predicted=float(p0.mean()),
            amplitude=float(watch[i,act,20+j].mean()))
        for k,s in enumerate(b.e.CAND):rec["weight_"+s]=float(watch[i,act,5*j+k].mean())
        allbands.append(rec)
    return row,out,bins,allbands


def score(home,i,key):
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    seal=tr.file(home,tr.FORE,key)
    order=tr.file(home,tr.ORDER,seal["parent"])
    book=p.inventory(home,seal["raw"])
    dest=home/RED/str(i)
    dest.mkdir(parents=True,exist_ok=True)
    files={}
    tables=dict(evidence=[],calibration=[],bins=[],bands=[])
    to=lambda v:torch.as_tensor(v,device="cuda",dtype=torch.double)
    for s,g in p.PLANS:
        tag=p.key(s,g)
        y=to(p.get(home,book,s,g,"answer").reshape(-1,16))
        m,n,nc=len(p.END),p.TOTAL,len(p.CENTERS)
        for t in TICKS:
            name=t+tag
            choices=tr.load(home,order,i,t,s,g)
            preds=tr.load(home,seal,i,t,s,g)
            a=torch.as_tensor(choices["choice"],device="cuda",dtype=torch.long)
            field=to(preds["field"])
            w,h=to(preds["audit"]),to(choices["estimate"])
            del choices,preds
            vals,err=reduce(field,y,a,n,m,nc)
            files[name]=save(dest/(name+".npz"),**{k:v.cpu().numpy()for k,v in vals.items()})
            ctx=dict(slot=i,clock=t,panel=s,gap=g)
            row,acc,bins,bands=diagnostics(ctx,field,y,a,err,w,h)
            tables["evidence"].append(row)
            tables["calibration"].extend(acc)
            tables["bins"].extend(bins)
            tables["bands"].extend(bands)
            del field,err,vals,a,w,h
            print("complete",i,name,len(y),flush=True)
    receipts={}
    for k,rows in tables.items():
        f=dest/(k+".csv")
        table(f,rows)
        receipts[k]=ar.stamp(f)
    ar.put(dest/"proof.json",dict(slot=i,seal=key,files=files,tables=receipts))


def proof(home,i,key):
    root=home/RED/str(i)
    doc=ar.get(root/"proof.json")
    assert doc["slot"]==i and doc["seal"]==key and len(doc["files"])==8
    return root,doc


def packed(home,i,t,s,g,key):
    root,doc=proof(home,i,key)
    name=t+p.key(s,g)
    return ar.load(root/(name+".npz"),doc["files"][name])


def crosscheck(home,i,key):
    seal=tr.file(home,tr.FORE,key)
    order=tr.file(home,tr.ORDER,seal["parent"])
    book=p.inventory(home,seal["raw"])
    root,doc=proof(home,i,key)
    rows=[]
    for s,g in p.PLANS:
        m=len(p.END)
        y=p.get(home,book,s,g,"answer").reshape(-1,16)
        starts=np.arange(0,len(y),m*len(p.CENTERS))
        for t in TICKS:
            fields=tr.load(home,seal,i,t,s,g)["field"]
            a=tr.load(home,order,i,t,s,g)["choice"]
            assert (a[:,FIXED]==np.arange(6)).all()
            ref=audit.direct(lambda j:fields[:,j],y,a,starts,m,READERS,ACTIONS)
            q=audit.compare(ref,packed(home,i,t,s,g,key))
            rows.append(dict(slot=i,clock=t,panel=s,gap=g,units=len(starts),**q))
            print("complete",i,t+p.key(s,g),q["max_score"],flush=True)
            del fields,ref
    assert len(rows)==8
    f=home/AUD/(str(i)+".csv")
    table(f,rows)
    ar.put(f.with_suffix(".json"),dict(slot=i,seal=key,sha=ar.stamp(f),
          proof=ar.stamp(root/"proof.json"),points=sum(q["points"]for q in rows),
          maximum=max(max(q["max_unit"],q["max_score"])for q in rows)))


if __name__=="__main__":
    stage,index,folder,key=sys.argv[1:]
    i=int(index)
    assert i in SLOTS
    configure()
    {RED:score,AUD:crosscheck}[stage](Path(folder),i,key)
    print("end",i,flush=True)
