"""H218. Conditional risk and direct stacking with a shared bank.

No inference-time retraining or sharing of query results across requests.
Each of the three trainable decisions uses the same architecture, example
stream and update limit. Both single-clock and step controls are reported.
"""
import math,time
import torch
from torch import nn
import torch.nn.functional as F
from . import panel217 as p
from .design80 import ctr,rms

MODES=("Radii","Direct","Rank")
DIMS=51
# Raw diagnostics, relation features, packet scales and a method indicator.
assert DIMS==14+9+12+p.M


class Net(nn.Module):
    def __init__(self,d=96):
        super().__init__()
        self.one=nn.Sequential(nn.Linear(DIMS,d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.two=nn.Sequential(nn.Linear(d*3,d),nn.SiLU(),nn.Linear(d,d//2),nn.SiLU(),nn.Linear(d//2,2))

    def forward(self,x,m):
        f=self.one(x)
        mean=(f*m[...,None]).sum(1,True)/m.sum(1,True)[...,None]
        high=f.masked_fill(~m[...,None],-1.e4).amax(1,True)
        return self.two(torch.cat([f,mean.expand_as(f),high.expand_as(f)],-1))


def getinputs(data,target):
    a=p.geometry(data)
    b=p.geometry(data,True)
    u,y,ok,s,ep=data
    Y=ctr(target)/s[:,None]
    error=rms(ctr(y)/s[:,None,None]-Y[:,None]).clamp_min(1.e-8)
    loss=error.log().clamp(-15.,4.)
    # Both geometries occur in training. Invalid legacy predictions are
    # omitted rather than being disclosed in distance features.
    return (*[torch.stack(rows)for rows in zip(a[:3],b[:3])],loss.float(),Y.float())


def objective(name,pred,z,m,w,y):
    f,s=pred.unbind(-1)
    ideal=w.masked_fill(~m,999.).amin(-1,True)
    # Shared reference is the best achievable individual radius on this
    # particular recording in training. Inference never receives it.
    if name=="Radii":
        # Fit median log radius, plus a conservative upper quantile.
        dif=w+4.-f
        e=F.smooth_l1_loss(dif,torch.zeros_like(dif),reduction="none",beta=.5)
        d=w+4.-s
        pin=torch.maximum(.84*d,-.16*d)
        return (((e+.75*pin)*m).sum(1)/m.sum(1)).mean()
    if name=="Rank":
        score=f.masked_fill(~m,-1.e4)
        logits=(-2.*(w-ideal)).masked_fill(~m,-1.e4)
        top=logits.softmax(-1)
        reward=(w-ideal).clamp_max(5.)
        regret=F.smooth_l1_loss(s,reward,reduction="none")
        return -(top*score.log_softmax(-1)).sum(1).mean()+.3*((regret*m).sum(1)/m.sum(1)).mean()
    assert name=="Direct"
    weights=(f+.35*s).masked_fill(~m,-1.e4).softmax(-1)
    point=torch.einsum("bc,bct->bt",weights,z)
    res=point-y
    # Smooth shift between the log error for accurately solved equations
    # and an absolute contrast error for the rougher cases.
    err=(res.square().mean(1)+1.e-13).sqrt()
    den=(y.square().mean(1)+1.e-5).sqrt()
    return ((err+1.e-6).log()+.4*err/den).mean()


def tic():
    torch.cuda.synchronize()
    return time.perf_counter()


def train(name,src,split,seed,steps,d=96,batch=128,limit=None):
    torch.manual_seed(seed)
    net=Net(d).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015,fused=True)
    X,Z,M,L,Y=src
    ids=torch.where(split)[0]
    # Each objective sees exactly the same sampled pairs, including
    # the random ablation of the frozen width bank.
    g=torch.Generator(device="cuda").manual_seed(55571+seed)
    sample=ids[torch.randint(len(ids),(steps,batch),generator=g,device="cuda")]
    drop=torch.randint(3,(steps,batch),generator=g,device="cuda").eq(0).long()
    begin=tic()
    for step,(i,h) in enumerate(zip(sample,drop)):
        if step%16==0:
            opt.param_groups[0]["lr"]=.00025+.00175*math.cos(math.pi*.5*step/steps)**2
        opt.zero_grad(set_to_none=True)
        x,m=X[h,i],M[h,i]
        out=net(x,m)
        loss=objective(name,out,Z[h,i],m,L[i],Y[i])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        if limit is not None and (step+1)%8==0 and tic()-begin>=limit:break
    seconds=tic()-begin
    assert torch.isfinite(loss)
    return net.eval(),dict(loss=float(loss),steps=step+1,seconds=seconds,
                           parameters=sum(x.numel()for x in net.parameters()))


def center(z,m,r2,strength=1.,iters=35):
    # Solve min_w r²·w - (1/2)wᵀD²w over the probability simplex.
    # D²/2 is conditionally negative semidefinite. Starting at the best
    # individual score, move toward the most violated constraint.
    z=z.double()
    r2=r2.double()
    cost=r2.masked_fill(~m,1.e12)
    idx=cost.argmin(-1)
    weights=F.one_hot(idx,p.M).to(z)
    norm=z.square().mean(-1)
    bias=cost-strength*norm
    eye=torch.eye(p.M,device=z.device,dtype=z.dtype)
    row=torch.arange(len(z),device=z.device)
    v=z[row,idx]
    for _ in range(iters):
        grad=bias+2.*strength*(z*v[:,None]).mean(-1)
        winner=grad.argmin(-1)
        step=z[row,winner]-v
        gap=(weights*grad).sum(-1)-grad[row,winner]
        ratio=(gap/(2.*strength*step.square().mean(-1)).clamp_min(1.e-25)).clamp(0.,1.)[:,None]
        v=v+ratio*step
        weights=weights+ratio*(eye[winner]-weights)
    return weights


def mean(y,w):return (y*w[...,None]).sum(1)


def masks(x,m):
    return x.masked_fill(~m,-1.e5).softmax(-1)


LABELS=("Dual","Lower","Upper","Strong","Min","Smooth","Sharp","Direct","Rank","Regret","Raw","Mix","Consensus",
        "Hybrid","Uniform","BankMedian","Spatial","Adaptive","Evidence","NoCov","Trust","NoDynamics","Current",
        "Geom","Hedge","Fixed","AdaptiveCut","NoPrior","Solve","Shared","Ratio","Full","Model","Blend","None")


@torch.no_grad()
def apply(data,nets,info=False):
    x,z,m,dist,r,s=p.features(data)
    u,y,valid,scale,extra=data
    q,pro,choice=[net(x,m).double()for net in nets]
    # Add 4 to the target during training. Undo only after evaluation.
    med,high=(q-4.).unbind(-1)
    high=torch.maximum(high,med)
    log=med*.65+.35*high
    def low(z):return F.one_hot(z.masked_fill(~m,1.e5).argmin(-1),p.M).double()
    def dual(log,k=1.,mask=m):
        return center(ctr(y)/scale[:,None,None],mask,(2.*log.clamp(-18.,4.)).exp(),k)
    soft=lambda x,t=1.:masks(-x*t,m)
    learned=dual(log)
    smooth=soft(log,2.)
    direct=soft(-pro[...,0]-.35*pro[...,1])
    rank=soft(-choice[...,0])
    reg=soft(choice[...,1],2.)
    physics=soft(r,3.)
    bary=soft(torch.zeros_like(r))
    spatial=low((torch.arange(p.M,device=y.device)-p.K).abs()[None].expand_as(m).float())
    adaptive=low((torch.arange(p.M,device=y.device)-p.K-1).abs()[None].expand_as(m).float())
    within=dist.masked_fill(~m[:,None],0.).sum(-1)/m.sum(-1,True)
    consensus=soft(log+.25*within.double().clamp_min(1.e-7).log(),2.)
    hybrid=.8*log+.2*r
    cov=dual(hybrid)
    include=lambda ids:torch.tensor([j in ids for j in range(p.M)],device=y.device)[None]&m
    nodyn=include((13,14,15))
    dyn=include((*range(13),15))
    noprior=include((*range(12),13,14,15))
    b=dual(log,mask=nodyn)
    now=dual(log,mask=dyn)
    no=dual(log,mask=noprior)
    gate=(log[:,p.Z]-log.masked_fill(~m,99.).amin(-1)).clamp_min(0.)
    trust=(1.-(-3.*gate).exp())[:,None]
    median=bary
    zz=ctr(y)/s[:,None,None]
    for j in range(6):
        v=mean(zz,median)
        median=soft((rms(zz-v[:,None])+1.e-5).log())
    hard=low(log)
    value=[learned,dual(med),dual(high),dual(log,.45),hard,smooth,soft(log,5.),direct,rank,reg,low(r),
           physics,consensus,cov,bary,median,spatial,adaptive,dual(r),soft(hybrid,2.),trust*learned+(1.-trust)*b,b,now,
           dual(log,1.4),.5*(learned+direct),.5*(direct+rank),.5*(learned+rank),no,.5*(learned+physics),
           (rank+direct+smooth)/3.,soft(log,1.),dual(.95*log+.05*r),.75*learned+.25*direct,
           .5*learned+.25*(direct+smooth),F.one_hot(m.long()[:,p.Z]*p.Z,p.M).double()]
    weights=torch.stack(value,1).double()
    assert len(value)==len(LABELS)and weights.isfinite().all()
    assert (weights.sum(-1)-1.).abs().amax()<1.e-5 and weights.min()>=-1.e-10
    weights=weights/weights.sum(-1,True)
    out=weights@y
    if info:return out,weights,torch.stack([med,high,log,r.double()],-1)
    return out
