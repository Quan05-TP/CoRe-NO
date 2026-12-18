"""Analytic baselines, fit only to normalized training objects.

Mean uses the training center mean. Harmonic is the unweighted discrete
Dirichlet extension through every missing site, with reflecting domain edges.
Ridge and Gaussian KRR use unpenalized intercepts. GP estimates a stationary,
direction-dependent covariance by displacement averaging the joint training
covariance, then projects the circulant embedding onto nonnegative power.
POD recovers truncated joint-field modes by regularized gappy least squares.

Three object folds select regularization and other hyperparameters by mean
object RMSE. Means, kernel distances, covariances and modes are refit in
each fold. The fixed binary layout and confidence are constant across cases.
No unrevealed exterior sites enter a joint covariance or a modal basis.
"""
from __future__ import annotations

import torch
from torch import nn


ARMS = ('Mean','Harmonic','Ridge','KRR','GP','POD')
PENALTIES = (1.e-8,1.e-6,1.e-4,.001,.01,.1,1.,10.)
WIDTHS = (.0625,.25,1.,4.,16.)
RANKS = (1,2,4,8,16,32,64,128,256,400)


def _layout(x):
    if not torch.is_tensor(x) or x.dtype!=torch.float32 or x.ndim!=4 or x.shape[1:]!=(3,20,20) or not len(x):
        raise ValueError('expected nonempty float32 [N,3,20,20] inputs')
    public = x[0,1:]
    mask = public[0]
    if (not torch.equal(x[:,1:],public.expand_as(x[:,1:])) or
            not torch.equal(mask,mask.bool().float()) or not mask.any() or
            mask[5:15,5:15].any() or not torch.isfinite(public).all()):
        raise ValueError('expected a fixed exterior-only sensor layout')
    ids = mask.flatten().nonzero().flatten()
    center = torch.arange(400,device=x.device).reshape(20,20)[5:15,5:15].reshape(-1)
    return ids,center


def _observed(x,ids):
    z = x[:,0].flatten(1).index_select(1,ids)
    if not torch.isfinite(z).all():
        raise ValueError('invalid observed values')
    return z.double()


def _distance(x,z):
    return (x.square().sum(1,True)+z.square().sum(1)[None]-2.*(x@z.T)).clamp_min(0.)


class Predictor(nn.Module):
    """The deployed map is affine in observations or in RBF evaluations."""
    def __init__(self,arm,layout,ids,coef,offset,choice,centers=None,gamma=None):
        super().__init__()
        self.arm,self.choice = arm,choice
        for k,v in dict(layout=layout,ids=ids,coef=coef,offset=offset,
                        centers=centers,gamma=gamma).items():
            self.register_buffer(k,None if v is None else v.detach().clone())
        self.params = sum(v.numel() for v in (coef,offset,centers,gamma) if v is not None)

    @torch.no_grad()
    def predict(self,x):
        if (not torch.is_tensor(x) or x.dtype!=torch.float32 or x.ndim!=4 or
                x.shape[1:]!=(3,20,20) or x.device!=self.layout.device or
                not torch.equal(x[:,1:],self.layout.expand_as(x[:,1:]))):
            raise ValueError('expected the training layout and device')
        if self.arm=='Mean':
            return self.offset.float().expand(len(x),-1).clone()
        z = _observed(x,self.ids)
        if self.centers is not None:
            z = torch.exp(-self.gamma*_distance(z,self.centers))
        return (z@self.coef+self.offset).float()

    forward = predict


def _harmonic(ids,center):
    mask = torch.ones(400,dtype=torch.bool,device=ids.device)
    mask[ids] = False
    free = mask.nonzero().flatten()
    xy = _coords(torch.arange(400,device=ids.device))
    a = ((xy[:,None]-xy[None]).abs().sum(-1)==1).double()
    lap = torch.diag(a.sum(1))-a
    lift = torch.linalg.solve(lap[free][:,free],a[free][:,ids])
    return lift[torch.searchsorted(free,center)].T


def _coords(ids):
    return torch.stack((ids//20,ids%20),1)


def _gp(x,y,ids,center):
    """Estimate translation-invariant covariance with masked lag counts."""
    z = torch.cat((x,y),1)
    xy = _coords(torch.cat((ids,center)))
    shift = (xy[:,None]-xy[None])%40
    lag = (40*shift[...,0]+shift[...,1]).flatten()
    empirical = (z.T@z/len(z)).flatten()
    sums = z.new_zeros(1600).scatter_add_(0,lag,empirical)
    counts = z.new_zeros(1600).scatter_add_(0,lag,torch.ones_like(empirical))
    cov = (sums/counts.clamp_min(1.)).reshape(40,40)
    spectrum = torch.fft.rfft2(cov).real.clamp_min(0.)
    stationary = torch.fft.irfft2(spectrum.to(torch.complex128),s=(40,40))
    k = stationary.flatten()[lag].reshape(len(xy),len(xy))
    d = x.size(1)
    return k[:d,:d],k[:d,d:]


def _bank(gram,rhs,lambdas):
    # All candidate solves share a single symmetric decomposition.
    val,u = torch.linalg.eigh((gram+gram.T)*.5)
    reg = lambdas*val.clamp_min(0.).mean().clamp_min(1.e-20)
    scale = (val.clamp_min(0.)[None,:]+reg[:,None]).reciprocal()
    return u@(scale[:,:,None]*(u.T@rhs))


def _families(arm,x,y,ids,center,chosen=None):
    """Yield a vectorized regularization path and its unpenalized intercept."""
    mx,my = x.mean(0,True),y.mean(0,True)
    u,v = x-mx,y-my
    penalties = PENALTIES if chosen is None else (chosen[1],)
    grid = x.new_tensor(penalties)
    if arm=='KRR':
        d = _distance(x,x)
        scale = d.triu(1).flatten()
        scale = scale[scale>0]
        median = scale.median().clamp_min(1.e-20) if len(scale) else x.new_tensor(1.)
        for width in (WIDTHS if chosen is None else (chosen[0],)):
            gamma = width/median
            k = torch.exp(-d*gamma)
            avg = k.mean(0,True)
            centered = k-avg-avg.T+avg.mean()
            alpha = _bank(centered,v,grid)
            alpha = alpha-alpha.mean(1,keepdim=True)
            yield width,penalties,alpha,my-avg@alpha,gamma
        return
    if arm=='POD':
        z = torch.cat((u,v),1)
        _,modes = torch.linalg.eigh(z.T@z)
        modes = modes.flip(1)
        ranks = sorted({min(r,len(x)-1,x.size(1)) for r in RANKS})
        for rank in (ranks if chosen is None else (chosen[0],)):
            left,right = modes[:x.size(1),:rank],modes[x.size(1):,:rank]
            beta = left@_bank(left.T@left,right.T,grid)
            yield rank,penalties,beta,my-mx@beta,None
        return
    g,rhs = _gp(u,v,ids,center) if arm=='GP' else (u.T@u,u.T@v)
    beta = _bank(g,rhs,grid)
    if arm=='GP':
        # A deterministic target has zero posterior cross covariance.
        # Do not borrow variance from other sites for this degenerate case.
        beta = beta.masked_fill((v.abs().amax(0)==0)[None,None,:],0.)
    yield None,penalties,beta,my-mx@beta,None


def _select(arm,x,y,ids,center,fold=None):
    rng = torch.Generator(device='cpu').manual_seed(7319)
    if fold is None:
        fold = (torch.randperm(len(x),generator=rng)%3).to(x.device)
    elif fold.shape != (len(x),) or set(fold.tolist()) != {0,1,2}:
        raise ValueError('expected three source folds')
    rows = {}
    for k in range(3):
        take = fold!=k
        train,labels = x[take],y[take]
        query,target = x[~take],y[~take]
        for variant,grid,beta,offset,gamma in _families(arm,train,labels,ids,center):
            a = query if gamma is None else torch.exp(-gamma*_distance(query,train))
            scores = ((a@beta+offset-target).square().mean(-1).sqrt()).sum(-1)
            for j,penalty in enumerate(grid):
                key = (variant,penalty)
                rows[key] = rows.get(key,0.)+scores[j]
    scores = torch.stack(list(rows.values()))/len(x)
    if not torch.isfinite(scores).all():
        raise ValueError('nonfinite cross-validation score')
    j = int(scores.argmin())
    return list(rows)[j],float(scores[j])


@torch.no_grad()
def fit(arm,x,y,fold=None):
    """Fit on a training split, with no task identifier or validation argument."""
    if arm not in ARMS:
        raise ValueError('unknown classical arm')
    ids,center = _layout(x)
    if (not torch.is_tensor(y) or y.dtype!=x.dtype or y.device!=x.device or
            y.shape!=(len(x),100) or not torch.isfinite(y).all()):
        raise ValueError('expected finite float32 [N,100] center labels')
    z,target = _observed(x,ids),y.double()
    choice = {}
    centers = gamma = None
    if arm=='Mean':
        coef,offset = None,target.mean(0,True)
    elif arm=='Harmonic':
        coef,offset = _harmonic(ids,center),target.new_zeros(1,100)
    else:
        if len(x)<6:
            raise ValueError('need at least six training objects for three folds')
        selected,score = _select(arm,z,target,ids,center,fold)
        _,_,coef,offset,gamma = next(_families(arm,z,target,ids,center,selected))
        coef,offset = coef[0],offset[0]
        if gamma is not None:
            centers = z
        choice = dict(penalty=selected[1],oof_rmse=score,folds=3)
        if arm=='KRR':
            choice['inverse_width'] = selected[0]
        if arm=='POD':
            choice['rank'] = selected[0]
    return Predictor(arm,x[0,1:],ids,coef,offset,choice,centers,gamma)
