"""Signed conditional continuation outside the unmeasured square.

Four disjoint translations supply tests of each response map. Fit an
unrestricted linear continuation in contrast space and a second one
with a spatially tied line-response kernel. For a two-sided profile the
latter retains independent signs for approaching and receding waves.
"""
import torch,numpy as np
from . import layout74 as l,physics74 as p,adapt74 as f

CAND=("SelfScale","AKR","Zero","Spatial","Transport","Residual","Line","Shared","Derivative")
K=len(CAND)
D=16
M=l.N
EPS=1.e-38
CHANNELS=4
# Candidate evidence is kept separate by design and expert.
PUBLIC=10
CODE=4
HIST=K*7+13
BEFORE=CODE+PUBLIC+HIST
AFTER=BEFORE+K*K+7
TOTAL=AFTER+K*16


def power(x):return x.square().mean(-1,True)


def mag(x):return power(x).clamp_min(EPS).sqrt()


def ball(x):return x/mag(x)


def cos(x,y):return (ball(x)*ball(y)).mean(-1,True)


def transform(v):return v.asinh().clamp(-10.,10.).float()


def pilot(x):
    z=x[...,:27].double().unflatten(-1,(3,9))
    a,b=z.diff(dim=-2).unbind(-2)
    c=p.ctr(z[...,2,:])
    u=mag(b)
    q=p.ctr(b)
    parts=[mag(q)/u,b.mean(-1,True)/u,mag(c).log()-u.log(),
        mag(a).log()-u.log(),cos(a,b),cos(q,c),cos(p.ctr(a),q),
        mag(b-a)/u,mag(p.ctr(b-a))/u,q.abs().amax(-1,True)/u]
    parts[1]=parts[1].abs()
    return (power(b)+.000004*power(c)).clamp_min(EPS).sqrt(),torch.cat(parts,-1)


def wave(v,g,j):
    # Rescale the three feature groups separately. Pairing time order
    # preserves the relative phase of the measured field and its change.
    x=f.increments(v,g,j)
    ix,_,*_=f.stencils(g,j,v.device)[-1]
    y=p.ctr(v[...,ix].double())
    old=p.ctr(v[...,9:18].double()-v[...,:9].double())
    u=mag(x)
    c=p.ctr(x)
    denom=(power(x)+.000004*power(y)).clamp_min(EPS).sqrt()
    phi=torch.cat([ball(c),.7*ball(y),1.25*ball(old)],-1)
    stats=[mag(c)/u,cos(c,y),mag(y).log()-u.log(),mag(old)/u,
           c.abs().amax(-1,True)/u]
    if j:
        t,r,s,b=p.scatter(v,j)
        stats+= [r/s.clamp_min(EPS),s.sqrt()/u.squeeze(-1)]
        stats[-2:]=[q[...,None]for q in stats[-2:]]
    else:stats+=[u*0.,u*0.]
    features=torch.cat(stats,-1)
    return denom,ball(c),phi,features


def maps(h,v,z,penalty):
    """Kernel regression & exact leave-one-corner-out predictions.

    Matrix z is [holes,20,output]. The query rows never appear in
    training. Use the block PRESS identity for one withheld corner at a time.
    """
    w=h.size(-1)
    kk=h@h.transpose(-2,-1)/w
    vv=v@h.transpose(-2,-1)/w
    eye=torch.eye(M,dtype=h.dtype,device=h.device)
    inv=torch.linalg.inv(kk+penalty*eye)
    coef=inv@z
    idx=torch.arange(M,device=h.device).view(l.S,-1)
    diag=inv[:,idx[:,:,None],idx[:,None,:]]
    corr=torch.linalg.solve(diag,coef[:,idx]).flatten(1,2)
    pred=z-corr
    return torch.cat([pred,vv@coef],1)


def across_line(v,j,z,scale):
    if not j:return torch.zeros_like(z[:,0:1]).expand(-1,v.size(1),-1)
    # Each row (or column) is a contrast. A shared linear operator
    # maps two exterior profiles to all four signed interior coordinates.
    lines=p.lines(v,j)
    phi=lines-lines.mean(-3,True)
    phi=phi.flatten(-2)/scale[...,None]
    goal=z.unflatten(-1,(4,4))
    if j==2:goal=goal.transpose(-2,-1)
    goal=goal-goal.mean(-2,True)
    h=phi[:,:M]
    # Accumulate disjoint block moments, downdate for cross-validation.
    q=h.unflatten(1,(l.S,5)).flatten(2,3)
    y=goal.unflatten(1,(l.S,5)).flatten(2,3)
    a=q.transpose(-1,-2)@q
    b=q.transpose(-1,-2)@y
    a=torch.cat((a.sum(1,True)-a,a.sum(1,True)),1)
    b=torch.cat((b.sum(1,True)-b,b.sum(1,True)),1)
    ridge=torch.eye(6,device=h.device,dtype=h.dtype)*4.
    coef=torch.linalg.solve(a+ridge,b)
    old=h.unflatten(1,(l.S,5))@coef[:,:l.S,None]
    now=phi[:,M:]@coef[:,l.S:,]
    y=torch.cat((old.flatten(1,2),now),1)
    if j==2:y=y.transpose(-2,-1)
    return y.flatten(-2)


def shared(v,j,z,scale):
    if not j:return torch.zeros_like(v[...,:16]).double()
    t,r,s,_=p.scatter(v,j)
    a=p.shape(t,j)
    def groups(x):
        u=x[:,:M].unflatten(1,(l.S,5)).sum(-1)
        return torch.cat([(u.sum(-1,True)-u).repeat_interleave(5,1),
                   u.sum(-1,True).expand(-1,v.size(1)-M)],1)
    raw=z*scale[:,:M]
    xy=groups((a[:,:M]*raw).mean(-1))
    denom=groups(s).clamp_min(EPS)
    coef=.5*((xy/denom).clamp(-1.,1.)+(groups(r)/denom).clamp(0.,1.))
    return a*coef[...,None]/scale


def single(g,j,x,y,v,anchor):
    allv=torch.cat((x,v),1)
    initial,dc=p.basis(allv,g,j,anchor)
    scale,sp,lag,other=wave(allv,g,j)
    main=initial[...,:3,:]/scale.unsqueeze(-1)
    target=p.ctr(y.double())/scale[:,:M]
    history=main[:,:M,0]
    old=maps(sp[:,:M],sp[:,M:],target,.38)
    residual=maps(lag[:,:M],lag[:,M:],torch.cat((target,target-history),-1),.22)
    trans,fix=residual.chunk(2,-1)
    signed=across_line(allv,j,target,scale)
    coherent=shared(allv,j,target,scale)
    contrast=(main[...,0,:]+main[...,1,:])*.5 if j==0 else initial[...,3,:]/scale
    bank=torch.cat((main,torch.stack([old,trans,fix+main[...,0,:],signed,coherent,contrast],-2)),-2)
    assert bank.shape==(*allv.shape[:2],K,16)
    return p.ctr(bank),scale,dc,other


def evidence(bank,scale,y,x,other):
    # All response-dependent features below have access only to the
    # 20 exterior targets. Equal weight per translation even when the
    # first side happens to have much higher amplitude.
    target=p.ctr(y.double())
    z=bank[:,:M]*scale[:,:M,None]
    err=p.rms(z-target[:,:,None])
    truth=p.rms(target)
    def regions(x):return x.unflatten(1,(l.S,5)).sum(2)
    risk=regions(err)/regions(truth[...,None]).clamp_min(EPS)
    dot=(z*target[:,:,None]).mean(-1).sum(1)
    power0=z.square().mean(-1).sum(1)
    t2=truth.square().sum(1,True)
    vals=(risk.mean(1),risk.std(1),risk.amax(1),(risk<1.).double().mean(1),
         dot/(power0*t2).clamp_min(EPS).sqrt(),power0.clamp_min(EPS).sqrt()/t2.clamp_min(EPS).sqrt(),
         (err<truth[...,None]).double().mean(1))
    q=x[...,:27].double().unflatten(-1,(3,9)).diff(dim=-2)
    a,b=q.unbind(-2)
    extra=torch.cat((other[:,:M].mean(1),cos(a,b).mean(1),
           mag(target).log().mean(1)-scale[:,:M].log().mean(1),scale[:,:M].log().std(1),
           mag(target).log().std(1),cos(p.ctr(a),p.ctr(b)).std(1),
           cos(p.ctr(a),p.ctr(b)).mean(1)),-1)
    return torch.cat([*vals,extra],-1)


def encode(g,j,x,y,free,paid,anchor):
    """If paid is absent, construct only the acquisition features."""
    q=free if paid is None else paid
    n,t=q.shape[:2]
    unit,pil=pilot(free)
    code=pil.new_zeros(n,t,CODE)
    code[...,j]=1.
    code[...,-1]=float(g==14)
    cur=x[:,:1]if paid is None else paid
    bank,scale,dc,spec=single(g,j,x,y,cur,anchor)
    old=evidence(bank,scale,y,x,spec)
    before=transform(torch.cat([code,pil,old[:,None].expand(-1,t,-1)],-1))
    assert before.shape[-1]==BEFORE
    if paid is None:return before
    f=bank[:,M:]
    gram=(f@f.transpose(-1,-2)/16.).flatten(-2)
    features=torch.cat((before,transform(torch.cat((gram,spec[:,M:]),-1)),f.flatten(-2).float()),-1)
    assert features.size(-1)==TOTAL and torch.isfinite(features).all()
    return before,features,scale[:,M:],dc[:,M:],unit
