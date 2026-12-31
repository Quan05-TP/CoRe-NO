"""Conditional transport test for a spatially held-out RMS response.

The data for a current query select probability measures on historical
proxy losses. Evaluate all finite mixtures in the proxy experiment. The
score is a decision margin under a specified uncertainty set. Its
generalization across physical regimes is measured separately.
"""
import torch
from . import transit84 as tr
from .design80 import rms,ctr
EPS=1.e-60
ARM=("Guard","Even","Reversed","Independent","All","Posterior","Directional","Historical",
     "Safe","Strong","Soft","Local","Full","Trim","Worst","Transfer","Linear","Fused",
     "NoCovariates","NoEvidence","Current","Stability","Broad","Anchor","PhaseOnly","Quiet")
LEVEL=(0.,.125,.25,.5,.75,1.)
REPORT=("spatial","exposure","unsettled","weight","value","margin","magnitude","raw",
        "posterior","support","signed","derivative","agreement","strength","predictable",
        "risk","disagreement","gap","direction","jump","joint")


def score(a,b):
    return (a*b).mean(-1)


def dot(a,b):
    return score(a,b)/(rms(a)*rms(b))


def weights(context):
    p=context[:,:20]
    x=context[:,20:]
    tau=p.std(1,keepdim=True).clamp(.28,1.5)
    dif=(x[:,:,None]-p[:,None])/tau[:,None]
    gap=dif.square().clamp_max(25.).mean(-1)
    ext=gap.amin(-1)
    jump=(x[...,-1]-p[...,-1].mean(1,True)).abs()
    sim=(-.66*gap).softmax(-1)
    trust=(1./(1.+(.6*ext).square()))*(1./(1.+(jump/2.6)**2.5))
    return sim,trust,jump,ext


def reduce(w,x):
    return torch.einsum("bti,bi...->bt...",w,x)


def logbase(a):
    return (a+.06).log()


def prior(a):
    # Reserve a comparable share of initial mass for each family.
    return a.new_tensor([.26,.1,.18,.08,.23,.08,.07]+[1./6]*6+[1./6]*6+[1./12]*6)


def posterior(z,scale,context,meta,x,raw):
    p,q=z[:,:20],z[:,20:]
    r=scale[:,:20]
    lim=r.mean(1,True)
    # Cap the leverage of isolated exterior events without assuming a
    # Gaussian noise scale. Query rows are independent in every operation.
    r=r/(lim+.08*r)
    size=rms(x)
    denom=(r*size).sum(1,True).clamp_min(1.e-30)
    sim,trust,jump,ext=weights(context)
    pop=(r/denom)[:,None].expand_as(sim)
    near=sim*r[:,None]
    near=near/(near@size.unsqueeze(-1)).clamp_min(1.e-30)
    loss=rms(p-x[:,:,None,None])
    block=((loss*r[:,:,None,None]).unflatten(1,(4,5)).sum(2)/
           (size*r).unflatten(1,(4,5)).sum(2).clamp_min(1.e-30)[:,:,None,None])
    distance=reduce(pop,loss)
    shifted=reduce(near,loss)
    spread=block.std(1)[:,None].clamp(0.,2.)
    common=torch.arange(tr.K,device=z.device)<7
    temp=prior(z).log()
    danger=(raw[:,20:]-1.).clamp(0.,3.)
    loss0=.75*logbase(distance)+.25*logbase(shifted)
    rawlog=-24.*loss0+temp
    cost=(.11*spread+.19*danger+.10*(1.-trust)[...,None,None]*(~common))
    logits=rawlog-17.*cost
    return (pop,near,trust,jump,ext,spread,rawlog,logits,distance,shifted,common)


def certify(prev,now,near,pop,x,trust):
    # The weighted reference and the increment are held constant while
    # checking all previous corners. Keep the full difference of norms.
    # Index 3 is the spatial predictor sharing the inferred marginals.
    base=prev[:,:,:,3]
    addition=prev[:,:,:,:3]-base[:,:,:,None]
    truth=x[:,None,:,:]
    r=truth-base
    a=now[:,:,3]
    shift=now[:,:,:3]-a[:,:,None]
    step=r.new_tensor(LEVEL)
    delta=addition[...,None,:]*step[:,None]
    size=rms(addition)
    movement=rms(shift)
    norm=rms(r)
    # Unit-free effect. A transported gain is measured as a fraction of
    # the actual proposed displacement, zero for null moves.
    reward=(norm[...,None,None]-rms(r[:,:,:,None,None]-delta))/size.clamp_min(1.e-16)[...,None]
    reward=reward.clamp(-step,step)
    assert torch.isfinite(reward).all()
    def dist(w):
        z=w[...,None]*size
        return z/z.sum(2,True).clamp_min(EPS)
    w=.70*dist(pop)+.30*dist(near)
    group=w.unflatten(2,(4,5)).sum(3)
    total=(w[...,None]*reward).unflatten(2,(4,5)).sum(3)
    eff=total/group[...,None].clamp_min(EPS)
    avg=total.sum(2)
    low=eff.amin(2)
    # Allow a shift toward a weak exterior region and an unmodelled
    # contamination fraction (possible gain bounded below by -step).
    rho=.18+.38*(1.-trust)
    eps=.008+.095*(1.-trust)
    ambient=avg+rho[...,None,None]*(low-avg)
    robust=(1.-eps[...,None,None])*ambient-eps[...,None,None]*step
    active=movement>.000001
    margin,idx=robust.max(-1)
    weight=step[idx]*active
    # Measures in physical units are recovered by multiplying by the
    # current scale at the caller, not by a donor's amplitude.
    return weight,margin*movement*active,avg,low,movement,robust,group


def solve(z,scale,context,meta,x,raw):
    p,q=z[:,:20],z[:,20:]
    r=scale[:,20:]
    pop,near,trust,jump,ext,spread,naive,logits,distance,local,mask=posterior(
                z,scale,context,meta,x,raw)
    # Estimate model weights in the spatial arm. This prevents direction
    # from changing the regularization, kernel or source weight.
    match=logits[:,:,3].softmax(-1)
    now=torch.einsum("btk,btjkd->btjd",match,q)
    prev=torch.einsum("btk,bijka->btija",match,p)
    coeff,improve,mean,least,motion,bounds,groups=certify(prev,now,near,pop,x,trust)
    diff=now[:,:,:3]-now[:,:,3:4]
    a=now[:,:,3]
    eligible=a[:,:,None]+diff*coeff[...,None]
    g,e,h=eligible.unbind(2)
    basic=a+diff[:,:,0]
    sig=meta[:,1:2]
    odd=meta[:,2:3]
    grad=meta[:,4:5]
    direction=dot(diff[:,:,0],-diff[:,:,2])
    criterion=((.48*sig+.33*odd+.19*grad-.36)/.43).clamp(0.,1.)
    reliability=(.70*trust+.30*trust.sqrt())*criterion
    # The precommitted sign is forward, even when reverse appears best
    # in the proxy task. The reverse intervention uses its own threshold.
    blend=lambda t,s:a+(t-a)*s[...,None]
    sign=blend(basic,reliability)
    smooth=blend(g,reliability)
    use=blend(g,.15+.85*criterion)
    end=blend(g,.12+.88*reliability)
    cont=blend(basic,(mean[:,:,0,-1]*5.+.5).clamp(0.,1.)*trust)
    def vote(v,j=3):
        return (v.softmax(-1)[...,None]*q[:,:,j]).sum(2)
    hist=vote(naive[:,:,3])
    nofit=vote(logits[:,:,0],0)
    anchor=vote(logits[:,:,3].masked_fill(~mask,-torch.inf))
    near0=vote(-25.*logbase(local[:,:,3])+prior(z).log())
    wide=vote(logits[:,:,3]*.50)
    base=vote(logits[:,:,3].index_fill(-1,
               torch.tensor([0,1,3,5,*range(7,tr.K)],device=z.device),-torch.inf))
    spread0=(spread[:,:,3]*match).sum(-1)
    excess=(match*raw[:,20:,3].clamp_max(10.)).sum(-1)
    forecast=(distance[:,:,3]*match).sum(-1)
    quiet=((forecast-.935)/.085).clamp(0.,1.)
    agree=dot(a,anchor)
    rawshift=(1.-trust)*(.2+.8*quiet)
    current=use+(base-a)*rawshift[...,None]
    stable=use*(1.-.7*quiet[...,None])
    low=blend(g,(least[:,:,0,-1]>0.)*trust)
    half=blend(g,.5*trust)
    high=blend(g,(trust>.75)*trust)
    direct=blend(g,((direction+.05)*1.5).clamp(0.,1.)*trust)
    skip=blend(basic,criterion)
    policy=blend(g,trust)
    strict=blend(g,((improve[:,:,0]-.0001)*1500.).clamp(0.,1.))
    out=torch.stack((g,e,h,a,basic,nofit,sign,hist,end,high,smooth,near0,
          use,stable,low,policy,cont,current,skip,direct,base,strict,wide,anchor,half,a*0.),-2)
    stats=torch.stack((forecast,jump,spread0,coeff[:,:,0],mean[:,:,0,-1],improve[:,:,0],
                 motion[:,:,0],excess,reliability,trust,sig.expand_as(r),grad.expand_as(r),
                 agree,criterion.expand_as(r),1.-forecast,rms(g),rms(g-a),ext,direction,
                 rawshift,odd.expand_as(r)),-1)
    assert len(ARM)==out.size(-2)and len(REPORT)==stats.size(-1)
    return out*r[...,None,None],stats


def read(h,q,g):return solve(*tr.packet(h,q,g))
