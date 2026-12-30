"""Development probe of whether archived improvements actually transfer.

For each proposed step, treat the two sides and four times as eight trials.
Calibrate on disjoint-side exterior examples, then assess transport to the
current paid locations via the *nonpilot* contrasts alone. No test target in
the decisions, and no measured H73 records in this file.
"""
import sys
from pathlib import Path
import torch
import numpy as np
from reach53.budget import configure,clock
from . import routing73 as r,compare73 as c,probe73 as dev,book70 as b
from .registry import ar,table,TICKS,SLOTS
from .report69 import archive

CAND=r.CAND
TRIALS=("H53","AKR","Kernel","Zero","Gain","NoRecord","HalfGain","Pool","Local","Worst","Cone",
        "Cost","Blind","Likely","Permit","Blocked","Noise","NoLaw","Check","Vote","Reweight","Hit")
SENSOR=("Uniform","Experiment","Pilot","TotalRisk","WithinLaw","ProxyMean","KnownLaw","Back")
center=r.center
size=r.size


def gauge(g,a,x,p):
    # Compare pilot-to-paid predictive density with and without the
    # history tilt. Constants cancel in this log likelihood ratio.
    q=r.phy.bank(g,a,x.device)
    pilot=r.phy.bank(g,-1,x.device)
    hist=r.phy.local(x,pilot.evidence(x[...,:27])[1])
    free=pilot.evidence(p[...,:27])[1]
    full=q.evidence(p)[1]
    def extra(e):
        return (q.lp+e+hist).logsumexp(-1)-(q.lp+e).logsumexp(-1)
    score=extra(full)-extra(free)
    post=r.phy.arguments(full,q.lp,0.)
    freq=post@q.family
    return score,freq


def agreement(g,x,p):
    # Compare increment polarity, acceleration, relative peak, smoothness
    # and phase with those of individual proxy pilots.
    u,h,_=r.e.pilot(x)
    v,t,_=r.e.pilot(p)
    spread=(t[:,:,None]-h[:,None]).abs().clamp_max(4.)
    energy=(v.log()-u.log().transpose(1,2)).abs().clamp_max(6.)
    dist=spread.mean(-1)+energy*.1
    return dist


def alter(g,a,x,y,p,h0,old,model,fields):
    n,t=p.shape[:2]
    full,d,base=c.predict(g,a,p,x,y,h0,old,model,fields)
    result={k:center(full[:,c.NEW.index(k)].reshape(n,t,16))for k in
                ("H73Gain","H73NoRecord","H73NoLaw","Reweighted","Kernel","KrigingGPU")}
    fv=center(base.reshape(n,t,16))
    step=result["H73Gain"]-fv
    paid=r.bank(g,a,p,h0,model)[0]
    exterior=center(old)
    label=center(y.double())
    errors=size(exterior-label[:,:,None])
    div=size(label)
    origin=exterior[:,:,0]
    dir0=exterior-origin[:,:,None]
    # Estimated gain along a marginal step starting at H53. Normalize
    # each loss by the side's response, keeping the original units.
    z=label-origin
    gap=errors[:,:,:1]-errors
    cross=(dir0*z[:,:,None]).mean(-1)
    squares=dir0.square().mean(-1)
    ids=r.e.groups(g,p.device).view(2,4,4)
    def collect(v):return v[:,ids].mean(-2).flatten(1,2)
    mass=collect(div[...,None])+1.e-22
    diff=collect(gap)/mass
    risk=collect(errors)/mass
    value=diff.mean(1)
    scatter=diff.std(1,unbiased=False)
    lower=value-.7*scatter
    # Symmetry under time-independent gain changes.
    probability=d[:,:r.K].view(n,t,r.K)
    k=(probability*lower[:,None]).sum(-1)
    local=agreement(g,x,p)
    uniform=torch.full_like(local,1./local.size(-1))
    w=(-4.*local).softmax(-1)
    gain=(w@gap)/((w@div[...,None])+1.e-25)
    like,_=gauge(g,a,x,p)
    def mix(v):
        w=v.softmax(-1)
        return (center(paid)*w[...,None]).sum(-2)
    def interp(z):return fv+z[...,None]*step
    raw=(.5+7.*k).clamp(0.,1.)
    logit=(.35+.6*like).sigmoid()
    spread=(local.amin(-1).neg()+.55)*7.
    permit=spread.sigmoid()
    blind=diff.mean(1)
    def slope(a):
        gain=(a@cross)/((a@squares)+1.e-25)
        return gain.clamp(0.,1.25)
    def cone(a):
        change=center(paid)-fv[:,:,None]
        return fv+(probability[...,None]*change*slope(a)[...,None]).sum(-2)
    permit2=permit*logit
    rel=(gain*probability).sum(-1)
    vote=(.5+8.*rel).clamp(0.,1.)
    steady=(.5+7.*(probability*blind[:,None]).sum(-1)).clamp(0.,1.)
    half=interp(.5*torch.ones_like(like))
    zero=torch.zeros_like(fv)
    values=[fv,result["KrigingGPU"],result["Kernel"],zero,result["H73Gain"],result["H73NoRecord"],
            half,mix(value[:,None]*30),mix(gain*30),mix(lower[:,None]*30),cone(uniform),cone(w),
            interp(steady),interp(logit),interp(permit),interp(raw),
            mix(-risk.mean(1)[:,None]*8.),result["H73NoLaw"],interp(permit2),interp(vote),
            logit[...,None]*result["H73Gain"]+(1.-logit[...,None])*result["H73NoRecord"],
            mix(.65*gain*20.+.35*lower[:,None]*20.)]
    assert len(values)==len(TRIALS)
    return torch.stack(values,2)


def trial(g,h,p,q,t,kit):
    x,y=b.data.gather(h,g)
    anchor,fields,rules=kit
    h0,hist=r.prepare(g,x)
    old=[r.records(g,a,x[:,:,a],y,hist,anchor)for a in range(6)]
    action=c.decisions(g,p,x,y,h0,old,rules)[0].long()
    losses=[]
    for a in range(6):
        v=alter(g,a,x[:,:,a],y,q[:,:,a],h0,old[a],anchor,fields)
        losses.append(size(v-center(t)[:,:,None]).flatten(0,1))
    l=torch.stack(losses,1)
    choices=[l.mean(1)]
    for k in SENSOR[1:]:
        j=action[:,c.SELECT.index("H73"+k if k in ("Experiment","Pilot")else k)]if k!="Back"else 3
        choices.append(l[torch.arange(len(l),device=h.device),j])
    out=torch.stack(choices,1)
    assert torch.isfinite(out).all()
    return out.sum(0).cpu().numpy()


@torch.no_grad()
def run(home,i,job):
    configure()
    inv=b.identities(home)
    records=[]
    for t in TICKS:
        kit=c.init(home,i,t)
        for g in dev.sims.GAPS:
            for p in dev.LABELED:
                start=clock("cuda")
                h,pil,q,z=dev.data(home,inv,p,g)
                n=max(1,min(80,1600//pil.shape[1]))
                total=[]
                for j in range(0,len(h),n):
                    sl=slice(j,j+n)
                    total.append(trial(g,h[sl],pil[sl],q[sl],z[sl],kit))
                a=np.stack(total).sum(0)
                a/=a[0,TRIALS.index("Zero")]
                np.testing.assert_allclose(a[:,TRIALS.index("Zero")],1.)
                for v,vec in zip(SENSOR,a):
                    records.append(dict(clock=t,gap=g,panel=p,sensor=v,**dict(zip(TRIALS,vec))))
                print("complete",i,t,g,p,round(clock("cuda")-start,3),flush=True)
    table(home/job/(str(i)+".csv"),records)
    print("end",i,flush=True)


def collect(home,job):
    from .report import read
    raw=[list(read(home/job/(str(i)+".csv")))for i in SLOTS]
    out=[]
    for records in zip(*raw):
        key={k:records[0][k]for k in ("clock","gap","panel","sensor")}
        assert all(all(x[k]==v for k,v in key.items())for x in records)
        row={k:np.mean([float(x[k])for x in records])for k in TRIALS}
        out.append(dict(key,**row))
    for t in TICKS:
        for v in SENSOR:
            z=[r for r in out if r["sensor"]==v and r["gap"]=="14"and r["clock"]==t]
            mean={k:np.mean([x[k]for x in z])for k in TRIALS}
            leaders=sorted(mean,key=mean.get)
            print(t,v,*[k+" "+str(round(mean[k],5))for k in leaders[:4]],flush=True)
    folder=home/job/"tables"
    table(folder/"checks.csv",out)
    archive(home,folder,["checks.csv"],"archive73_")


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    if i=="collect":collect(Path(home),job)
    else:run(Path(home),int(i),job)
