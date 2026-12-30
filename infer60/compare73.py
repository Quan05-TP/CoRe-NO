"""Shared forward implementation. No queries communicate across histories."""
import numpy as np
import torch
from . import gain73 as learn,routing73 as r,book70 as b
from .registry import ar,SLOTS,TICKS

LEARNED=tuple("H73"+k for k in learn.HEADS)
TRAINED=tuple("H73"+k for k in learn.RULES)
HEUR=("TotalRisk","KnownLaw","WithinLaw","ChangeBound","PilotOnly","ProxyMean","ProxyWorst")
RAW=("KrigingGPU","Kernel","Dynamic","Reweighted")
CHECKS=("EqualBlend","HalfUpdate","DoubleUpdate","Trust","Suppress","Swap","FlatMemory")
CHECKED=("CheckGain","CheckDirect","CheckNoLaw","CheckNoWitness","PermitGain","EvidenceGain")
NEW=CHECKED+LEARNED+RAW+CHECKS
ORIGINAL=TRAINED+HEUR
SELECT=("WithinLaw",)+tuple(k for k in ORIGINAL if k!="WithinLaw")
PAIRED=CHECKED[:4]+LEARNED
POLICIES=SELECT[:1]+TRAINED
EVIDENCE=2*r.K+5
AUDIT=EVIDENCE+10
FORECAST=5+6


def weights(home,i):
    output={}
    rows=[]
    for role,names in zip(learn.TASKS,(learn.HEADS,learn.RULES)):
        draw=set()
        for t in TICKS:
            idx=set()
            for name in names:
                d,_=learn.verify(home,i,t,role,name)
                s=d["stats"]
                draw.add(s["draw"])
                idx.add(d["train"])
                output["_".join((role,t,name))]=d["file"]
                rows.append(dict(slot=i,clock=t,role=role,method=name,sha=d["file"],draw=s["draw"],
                      train=d["train"],parameters=s["parameters"],used_steps=s["used"][t][0],
                      used_seconds=s["used"][t][1],fixed_seconds=s["used"]["fixed"][1],
                      time_steps=s["used"]["time"][0],seconds=s["seconds"]))
            assert len(idx)==1
        assert len(draw)==1
    output["SelfScale"]=b.replay.old.match68.verify(home,i,learn.data.src.BASE)["file"]
    return output,rows


def init(home,i,t,buy=None,device="cuda"):
    anchor=b.replay.old_model(home,i,"SelfScale",t,device)
    def group(role,names):
        return {name:learn.get(home,i,t,role,name,device)[0]for name in names}
    return (anchor,group("learn",learn.HEADS)if buy!=True else None,
                group("decide",learn.RULES)if buy!=False else None)


def decisions(g,pil,x,y,h0,past,nets):
    desc,cost=plan=r.action(g,pil,h0)
    z=torch.stack([r.before(g,a,pil,past[a],x[:,:,a],y,*plan)for a in range(6)],2)
    preds=[nets[k](z.flatten(0,1))for k in learn.RULES]
    best=preds[0]
    stack=[u.argmin(-1)for u,_ in preds]
    stack.extend(cost[...,j].argmin(-1).flatten()for j in (0,1,2,5))
    stack.append(r.phy.decide(g,pil,h0,weight=0.).flatten())
    heat=torch.stack([r.size(r.center(p[:,:,0]-y.double()))for p in past],2)
    for vec in (heat.mean(1),heat[:,r.e.groups(g,pil.device)].mean(2).amax(1)):
        stack.append(vec.argmin(-1,True).expand(-1,pil.size(1)).flatten())
    assert len(stack)==len(SELECT)
    audit=torch.cat((best[0][...,None],best[1],cost.flatten(0,1)),-1)
    return torch.stack([stack[ORIGINAL.index(k)]for k in SELECT],1).byte(),audit


def exposure(g,a,x,p,h0):
    pilot=r.phy.bank(g,-1,p.device)
    paid=r.phy.bank(g,a,p.device)
    free=pilot.evidence(p[...,:27])[1]
    full=paid.evidence(p)[1]
    def tilt(z):
        return (paid.lp+z+h0).logsumexp(-1)-(paid.lp+z).logsumexp(-1)
    ratio=tilt(full)-tilt(free)
    u,h,_=r.e.pilot(x)
    v,t,_=r.e.pilot(p)
    distance=(t[:,:,None]-h[:,None]).abs().clamp_max(4.).mean(-1)
    distance=distance+.1*(v.log()-u.log().transpose(1,2)).abs().clamp_max(6.)
    match=((.55-distance.amin(-1))*7.).sigmoid()
    hold=(.35+.6*ratio).sigmoid()
    return torch.stack((match*hold,match,hold,ratio),-1).flatten(0,1)


def predict(g,a,q,x,y,h0,past,net,nets):
    z,u=r.after(g,a,x,y,q,h0,past,net)
    n=z.size(0)*z.size(1)
    f=z.flatten(0,1)
    u=u.flatten(0,1)
    out=[nets[k](f)for k in learn.HEADS]
    result=torch.stack([v.double()*u for v,_ in out],1)
    diagnostics=out[0][1].double()
    bank=f[:,r.PAID:].double().view(n,r.K,16)*u[:,None]
    # Retain exact base to double precision in the diagnostic group. Scaled
    # copies in the learner use float, exactly as in the training code.
    base=b.ex.packets(net,q,g,a).double().view(n,16)
    pred=result[:,0]
    anchor=r.center(base)
    incr=r.center(pred-base)
    extras=[bank[:,j]for j in (1,3,4,5)]
    extras.extend((base+r.center(bank.mean(1)-base),base+.5*incr,base+2*incr,
                   torch.where(diagnostics[:,[-3]]>.5,pred,base),
                   torch.where(diagnostics[:,[-4]]>.5,pred,base.mean(1,True))))
    # Blockwise negative control. Misassign gains among the physical
    # proposals in memory only, leaving the purchased values untouched.
    def variant(flat):
        d=f.clone()
        v=d[:,r.PAID-r.MEMORY:r.PAID]
        if flat:v.zero_()
        else:
            a0=v[:,:9*r.K].reshape(n,9,r.K)
            a0.copy_(a0.roll(2,2))
        return nets["Gain"](d)[0].double()*u
    extras.extend((variant(False),variant(True)))
    controls=exposure(g,a,x,q,h0)
    guarded=[]
    for k,j in (("Gain",0),("Direct",0),("NoLaw",0),("NoWitness",0),("Gain",1),("Gain",2)):
        raw=result[:,learn.HEADS.index(k)]
        guarded.append(base+controls[:,j:j+1]*r.center(raw-base))
    audit=torch.cat((diagnostics,controls,r.size(anchor)[:,None],r.size(incr)[:,None],
                    u,f[:,r.BASIC+r.CROSS+r.PHASE-4:r.BASIC+r.CROSS+r.PHASE-1].double().sinh()),1)
    assert audit.shape==(n,AUDIT)
    all_fields=torch.cat((torch.stack(guarded,1),result,torch.stack(extras,1)),1)
    assert all_fields.shape==(n,len(NEW),16)
    return all_fields,audit,base


def evaluate(g,x,y,nets,pilot=None,paid=None):
    anchor,fields,rules=nets
    h0,hist=r.prepare(g,x)
    past=[r.records(g,a,x[:,:,a],y,hist,anchor)for a in range(6)]
    out={}
    if pilot is not None:
        out["choice"],out["estimate"]=decisions(g,pilot,x,y,h0,past,rules)
    if paid is not None:
        items=[predict(g,a,paid[:,:,a].contiguous(),x[:,:,a],y,h0,past[a],anchor,fields)
               for a in range(6)]
        out["field"],out["audit"],out["base"]=[torch.stack(vals,1)for vals in zip(*items)]
    return out
