"""Infer the constant spatial component from paid exterior records.

An unknown reference level is different from a constant *change*. A model
of centered spatial patterns cannot identify the second. Include competing
mean and stationary continuations and score their level errors explicitly.
"""
from pathlib import Path
import time,sys,torch
from . import shell75 as s,bridge76 as b,adapt74 as a,layout74 as l
from . import opened80 as op,selective80,grid80,choose_dev80
from .registry import table

EPS=1.e-30
NAMES=("Still","Average","Median","AKR","Stat","Ordinary","Local","Cold","Prior","Diffuse",
       "Recent","Robust","Front","Half","Low","Shift")
VOTE=("Vote","Prudent","Block","Small","Focused","MostLocal","Blend","Simple","Clean","Minimax")


def quantile(x):
    return x.median(-1).values


def proposal(x,g,past):
    ell,raw=b.infer(g,0,x,None)
    law=s.bank(g,0,x.device)
    m,free,prec,det,v=b.meanfield(g,0,x.device)
    d=x[...,law.a].double()-x[...,law.b].double()
    avg=d.mean(-1)
    med=quantile(d)
    past0,stat=past
    raw0=d@m.mean(-1).T
    free0=d@free.mean(-1).T
    def avg0(z,t):
        return (z.softmax(-1)*t).sum(-1)
    u=.60*raw+.35*stat.clamp_min(-20.)
    t=.60*ell+.35*past0.clamp_min(-20.)
    zero=avg*0.
    gp=avg0(u,raw0)
    kr=avg0(t,free0)
    local=avg0(.70*raw,raw0)
    distant=avg0(.75*stat,raw0)
    cold=avg0(.70*ell,free0)
    wide=avg0(.28*u,raw0)
    akr=a.akr(x,g,0).mean(-1)
    # For predominantly quiet exteriors, a few isolated hot exterior sites
    # can be less useful than the many neighboring quiet measurements.
    lim=(quantile((d-med[...,None]).abs())*3.5).clamp_min(EPS)
    trim=med+(d-med[...,None]).clamp(-lim[...,None],lim[...,None]).mean(-1)
    burst=((d.abs().mean(-1)+EPS)/(s.rms(d)+EPS)).square()
    front=burst*gp+(1.-burst)*trim
    w=quantile(d.abs())/(s.rms(d)+EPS)
    smooth=gp*w.clamp(0.,1.)
    out=torch.stack((zero,avg,med,akr,gp,kr,local,cold,distant,wide,
         .5*(cold+local),trim,front,.5*gp,smooth,.5*(gp+kr)),-1)
    return out,d


def features(d):
    u=s.rms(d).clamp_min(EPS)
    dev=s.rms(s.center(d)).clamp_min(EPS)
    return torch.stack((dev/u,quantile(d.abs())/u,
                  d.abs().mean(-1)/u,(u/dev).log().clamp(-5.,5.),
                  (d.abs().amax(-1)/u).log1p()),-1)


def offsets(h,q,g):
    x,y=l.gather(h,g)
    x=x[:,:,0]
    e=b.infer(g,0,x,None)
    qq=[z.unflatten(1,(4,5)).mean(2) for z in e]
    leave=[((z.sum(1,True)-z)/3.).repeat_interleave(5,dim=1) for z in qq]
    act=[z.mean(1,True)for z in qq]
    past,d=proposal(x,g,leave)
    now,u=proposal(q,g,act)
    level=y.mean(-1)
    err=(past-level[...,None]).abs()
    scale=s.rms(y)
    width=scale.sum(1,True).clamp_min(EPS)
    score=err.sum(1)/width
    by=err.unflatten(1,(4,5)).sum(2)/scale.unflatten(1,(4,5)).sum(2,True).clamp_min(EPS)
    feat=features(d)
    cost=(features(u)[:,:,None]-feat[:,None]).square().mean(-1)
    kernel=(-5.*cost).softmax(-1)
    loc=(kernel@err)/(kernel@scale[...,None]).clamp_min(EPS)
    global0=score[:,None].expand_as(loc)
    robust=global0+.15*by.std(1)[:,None].clamp_max(4.)
    shift=(s.rms(u)/(s.rms(d).mean(1,True)+EPS)+EPS).log().abs()
    prior=score.new_tensor([1.,.4,.4,1.,1.,1.,.6,.6,.33,.33,.33,.2,.33,.4,.4,.4]).log()
    def mix(loss,a,reason=0.):
        return ((-a*(loss+.04).log()+prior+reason).softmax(-1)*now).sum(-1)
    small=prior*0.
    small[0]=1.
    p=global0*.78+loc*.22
    vote=mix(global0,24.)
    stable=mix(robust,16.,small)
    selected=mix(p,20.)
    low=mix(p,9.,small*.4)
    confidence=(1./(1.+((shift/1.65)**3)))*.85
    complement=now[...,4]*.75+.25*now[...,12]
    combined=confidence*selected+(1.-confidence)*complement
    reference=(s.rms(u)+EPS)[...,None]
    capped=now.clamp(-reference*1.5,reference*1.5)
    simple=mix(global0,45.)
    clean=((-21.*(p+.05).log()+prior).softmax(-1)*capped).sum(-1)
    hard=mix(.5*global0+.5*by.amax(1)[:,None],24.)
    return torch.cat((now,torch.stack((vote,stable,mix(robust,16.),low,
                            selected,mix(loc,16.),combined,simple,clean,hard),-1)),-1)

@torch.no_grad()
def run(job,home,store):
    torch.set_num_threads(3)
    bank=choose_dev80.rows(store,"cpu")
    rows=[]
    begin=time.time()
    for p,d,g,h,q,y in op.studies(home,(14,4),"cpu"):
        v=bank[p,g]
        assert torch.equal(v["y"],y)
        spatial=s.center(selective80.value(*[v[k]for k in grid80.LABELS])[0][...,0,:])
        z=torch.cat([offsets(u,w,g)for u,w in zip(h.split(32),q.split(32))])
        delta=(spatial-y)[:,:,None]+z[...,None]
        full=s.rms(delta).sum((0,1))/s.rms(y).sum()
        dc=(z-y.mean(-1,True)).abs().sum((0,1))/y.mean(-1).abs().sum()
        assert torch.isfinite(full).all()and torch.isfinite(dc).all()
        names=NAMES+VOTE
        for k,e,v0 in zip(names,full,dc):
            rows.append(dict(panel=p,gap=g,name=k,full=float(e),dc=float(v0)))
        print(p,g,names[full.argmin().item()],round(float(full.min()),5),
               " ".join("%.4f"%full[names.index(k)] for k in ("Still","Stat","AKR","Vote","Block","Blend")),
               round(time.time()-begin,2),flush=True)
    table(job/"development.csv",rows)
    for g in (14,4):
        err=torch.tensor([r["full"]for r in rows if r["gap"]==g]).reshape(-1,len(names)).mean(0)
        print(g," ".join(f"{k} {float(e):.5f}"for k,e in zip(names,err)),flush=True)
    print("end",flush=True)


if __name__=="__main__":
    job,path,folder=sys.argv[1:]
    run(Path(job),Path(path),Path(folder))
