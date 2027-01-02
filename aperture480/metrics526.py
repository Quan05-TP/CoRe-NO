"""Image- and cell-level metrics. No dataset access in this module."""
import torch
from torch.nn import functional as F
from assessment514 import general,edge,blocks

def ssim_both(x,y,r):
    # Non-overlapping with the boundary padding used by skimage default SSIM.
    # Evaluate only the valid 7x7 windows and use sample covariance.
    a,b,x2,y2,xy=F.avg_pool2d(torch.stack([x,y,x*x,y*y,x*y],1),7,1).unbind(1)
    va=(x2-a*a)*(49./48.)
    vb=(y2-b*b)*(49./48.)
    cov=(xy-a*b)*(49./48.)
    ans=[]
    for size in (r,r.new_full(r.shape,1.2)):
        c1=(.01*size[:,None,None]).square()
        c2=(.03*size[:,None,None]).square()
        q=((2.*a*b+c1)*(2.*cov+c2))/((a*a+b*b+c1)*(va+vb+c2))
        ans.append(q.mean((1,2)))
    return ans

def bp_metrics(x,y):
    assert x.shape==y.shape and x.ndim==3 and x.shape[1:]==(256,256)
    x,y=x.double(),y.double()
    e=x-y
    r=x.amax((1,2))-x.amin((1,2))
    err=e.square().mean((1,2)).sqrt()
    # All counts are recorded. Constant output gets fixed-range scores and
    # both prediction-range metrics are explicitly undefined.
    invalid=r<=0.
    dynamic=torch.where(invalid,torch.full_like(r,float('nan')),r)
    a,b=ssim_both(x,y,dynamic)
    return dict(rmse=err,mae=e.abs().mean((1,2)),ssim=a,ssim_fixed=b,psnr=20.*torch.log10(dynamic/err),
                psnr_fixed=20.*torch.log10(1.2/err),degenerate=invalid.double(),span=r)

def predicted_risk(log_edge_scale):
    # Use the same block average of positive scales as in assessment514.
    return blocks(log_edge_scale.float().exp())

def energy(x):return blocks(F.pad(edge(x).square(),(0,1,0,1)))

def selected_metrics(error,pred,risk,cue):
    # For the same predictor define casewise regret with oracle and fixed cues.
    cost=energy(error)
    strength=energy(cue)
    support=strength.argsort(dim=1,descending=True,stable=True)[:,:205]
    area=lambda x:x.gather(1,support)
    base=area(cost)
    out={'cell':base.mean(1).sqrt()}
    scores={'risk':risk,'energy':strength,'detail':energy(pred),
            'change':energy(pred-cue),'oracle':cost}
    cnt=torch.arange(1,206,device=error.device)[None]
    for tag,value in scores.items():
        order=area(value).argsort(dim=1,stable=True)
        v=base.gather(1,order)
        for suffix,keep in (('50',103),('80',164)):
            out[tag+suffix]=v[:,:keep].mean(1).sqrt()
        out[tag+'AURC']=(v.cumsum(1)/cnt).clamp_min(0.).sqrt().mean(1)
    # Secondary rank checks stratified by observable gradient energy.
    # Split 205 ordered cells into five disjoint groups of 41, and select
    # the 21 lowest-risk cells per group vs selecting the 21 weakest.
    group=base.reshape(-1,5,41)
    priority=area(risk).reshape(-1,5,41)
    out['stratified']=group.gather(2,priority.argsort(dim=2,stable=True)[:,:,:21]).mean((1,2)).sqrt()
    out['stratified_energy']=group[:,:,-21:].mean((1,2)).sqrt()
    out['stratified_oracle']=group.sort(2).values[:,:,:21].mean((1,2)).sqrt()
    return out

def pressure_metrics(pred,ref,risk,cue):
    assert pred.shape==ref.shape==cue.shape and pred.shape[1:]==(256,256)
    x=pred.float().clamp(0.,1.)
    err=x-ref.float()
    out=general(err,ref)
    if risk is not None:
        assert risk.shape==(len(x),1024)
        out.update(selected_metrics(err,x,risk,cue))
    return out
