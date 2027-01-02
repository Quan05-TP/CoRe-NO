"""Pre-specified structure diagnostics on raw-pressure reconstructions."""
import torch
from torch.nn import functional as F
from structure514 import edge

def norm(x):
    return x.flatten(1).norm(dim=1).clamp_min(1.e-8)

def general(e,y):
    a=e.square().mean((1,2)).sqrt()
    mask=(y>.001)
    out=dict(relative=norm(e)/norm(y),rmse=a,foreground=norm(mask*e)/norm(mask*y),
             outside=norm((~mask)*e)/(~mask).sum((1,2)).clamp_min(1).sqrt(),
             gradient=norm(edge(e))/norm(edge(y)))
    for k in (1,4,12):
        v=lambda x:torch.cat([(x[:,k:,:]-x[:,:-k,:]).flatten(1),
                                 (x[:,:,k:]-x[:,:,:-k]).flatten(1)],1)
        out['contrast'+str(k)]=norm(v(e))/norm(v(y))
    return out

def blocks(x):
    return F.avg_pool2d(x[:,None],8,8).flatten(1)

def selective(e,p,g,cue):
    # An observation-only support mask avoids estimating precision on the
    # majority of the empty background. No test data set thresholds here.
    # Keep exactly the top 20 percent of cells by seed gradient energy.
    cost=blocks(F.pad(edge(e).square(),(0,1,0,1)))
    grad=lambda z:blocks(F.pad(edge(z).square(),(0,1,0,1)))
    score=grad(cue)
    support=score.argsort(dim=1,descending=True,stable=True)[:,:205]
    area=lambda x:x.gather(1,support)
    base=area(cost)
    ans={'cell':base.mean(1).sqrt()}
    candidates={'risk':blocks(g.exp()),'energy':score,'detail':grad(p),
                'change':grad(p-cue),'oracle':cost}
    for tag,value in candidates.items():
        order=area(value).argsort(dim=1,stable=True)
        v=base.gather(1,order)
        ans[tag+'50']=v[:,:103].mean(1).sqrt()
        ans[tag+'80']=v[:,:164].mean(1).sqrt()
        m=torch.arange(1,v.size(1)+1,device=v.device)
        ans[tag+'AURC']=(v.cumsum(1)/m[None]).clamp_min(0.).sqrt().mean(1)
    return ans

def summary(out,target,cue,full=False):
    p,r,g=out
    p=p.clamp(0.,1.)
    err=p-target
    rows=general(err,target)
    if full:rows.update(selective(err,p,g,cue))
    return rows
