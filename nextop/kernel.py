"""Adaptive separable kernel regression on a panel of sparse field observations.

Fit depends only on the reference panel. Calibration uses analytic leave-object-
out predictions at observed locations and a second set of predictions that
also remove a contiguous spatial region from every reference field. Separate
channel-wise convex mixtures adapt to the distance from observed support.
All buffers are serializable. No task name or validation output is consumed.
"""
import torch
from torch import nn

from .response import summaries, valid_inputs


# Spatial length, shape, nugget. The last two kernels broaden the prior
# beyond stationary covariance using a coordinate warp and a quadratic trend.
SPATIAL = ((.085, "m32", .005), (.22, "m32", .003), (.36, "rbf", .002),
           (.23, "layer", .01), (.5, "trend", .01))
DRIVERS = ((0, "linear", .005), (0, "quadratic", .02),
           (1, "linear", .005), (1, "quadratic", .02),
           (1, "rbf", .01), (1, "wide", .1),
           (2, "linear", .005), (2, "quadratic", .02),
           (2, "rbf", .01), (2, "wide", .1),
           (3, "linear", .005), (3, "rbf", .02))


def _describe(x, mask, mu, sd):
    # Use only observed driver values. Include coordinates for objects whose
    # shape varies, but retain the same feature dimension across token counts.
    xy = x[..., :2].double().masked_fill(~mask[..., None], 0.)
    v = ((x[..., 2:].double()-mu)/sd).clamp(-8., 8.).masked_fill(~mask[..., None], 0.)
    t = torch.cat((xy, v), dim=2)
    count = mask.sum(1, keepdim=True).clamp_min(1)
    mean = t.sum(1)/count
    spread = ((t-mean[:, None]).square()*mask[..., None]).sum(1)/count
    simple = torch.cat((mean, spread.sqrt()), 1)
    # Functional projections are permutation invariant. The additional
    # first and last token bank is useful for time-ordered boundary traces.
    moments = summaries(torch.cat((xy, t), dim=2), mask)
    ids = torch.arange(t.shape[1], device=x.device)[None].expand_as(mask)
    first = ids.masked_fill(~mask, t.shape[1]).amin(1, keepdim=True)
    last = ids.masked_fill(~mask, 0).amax(1, keepdim=True)
    edge = t.gather(1, torch.cat((first, last), 1).clamp_max(t.shape[1]-1)[..., None].expand(-1, -1, 8))
    return simple, moments, torch.cat((simple, moments, edge.flatten(1)), 1), edge.flatten(1)


def _standardize(x, center, scale):
    # Zero is the sentinel for a dropped constant coordinate.
    y = ((x-center)*scale).clamp(-8., 8.)
    return y/(scale > 0).sum().clamp_min(1).sqrt()


def _grams(a, b):
    cross = [u@v.T for u, v in zip(a, b)]
    dist = [(u.square().sum(1, keepdim=True)+v.square().sum(1)[None]-2.*g).clamp_min(0.)
            for u, v, g in zip(a, b, cross)]
    mats = []
    for i, kind, _ in DRIVERS:
        if kind == "linear":
            mats.append(cross[i])
        elif kind == "quadratic":
            mats.append(cross[i]+.25*cross[i].square())
        else:
            mats.append(torch.exp(-dist[i]*(.15 if kind == "wide" else .85)))
    return torch.stack(mats)


def _driver_maps(gram, eligible):
    """Kriging with free intercept and exact leave-one-out via precision.

    Ineligible columns have no mass. The intercept and the training-object
    row are removed analytically. An object with no remaining peer has
    zero calibration weight in the caller.
    """
    m = eligible.to(gram.dtype)
    ridge = gram.new_tensor([s[2] for s in DRIVERS])
    K = gram*m[:, None]*m[None]
    K.diagonal(dim1=-2, dim2=-1).add_(ridge[:, None])
    eye = torch.eye(len(m), device=K.device, dtype=K.dtype)
    inverse = torch.cholesky_solve(eye.expand_as(K), torch.linalg.cholesky(K))
    inverse = inverse*m[:, None]*m[None]
    h = inverse.sum(-1)
    offset = h/h.sum(-1, keepdim=True).clamp_min(1.e-15)
    precision = inverse-h[:, :, None]*offset[:, None, :]
    smoother = gram@precision+offset[:, None]
    # For eligible rows this is I-D^-1 P. For entirely held-out rows
    # use the ordinary query operator, since no self label exists.
    den = precision.diagonal(dim1=-2, dim2=-1)
    loo = torch.where(eligible[None, :, None], -precision/den[:, :, None].clamp_min(1.e-14),
                      smoother)
    loo.diagonal(dim1=-2, dim2=-1).zero_()
    return loo, precision, offset


def _features(x, centers, spec):
    ell, kind, _ = spec
    p = 2.*x-1.
    if kind == "trend":
        a, b = p.unbind(-1)
        return torch.stack((a, b, a*b, a*a, b*b, p.norm(dim=-1)), dim=-1)
    if kind == "layer":
        warp = lambda q: torch.asin((2.*q-1.).clamp(-1., 1.))/torch.pi
        x, centers = warp(x), warp(centers)

    def covariance(a, b):
        d = torch.cdist(a.reshape(-1, a.shape[-1]), b).reshape(*a.shape[:-1], len(b))/ell
        if kind == "m32":
            d = d*(3.**.5)
            return (1.+d)*torch.exp(-d)
        return torch.exp(-.5*d.square())

    # Nyström features are exact on the observed sites up to jitter when
    # each common location is a center. Otherwise use a fixed 7x7 lattice.
    K = covariance(centers, centers)
    K.diagonal().add_(1.e-6)
    grid = covariance(x, centers)
    L = torch.linalg.cholesky(K)
    return torch.linalg.solve_triangular(L, grid.reshape(-1, len(K)).T,
                                         upper=False).T.reshape_as(grid)


def _site_fit(phi, y, weight, ridge):
    """Independent regularized maps on every object's visible point set."""
    m = weight.sum(1, keepdim=True)
    w = weight/m.clamp_min(1.e-16)
    mean_x = (w[:, :, None]*phi).sum(1, keepdim=True)
    mean_y = (w[:, :, None]*y).sum(1, keepdim=True)
    z = phi-mean_x
    left = (z*(w*(weight > 0).sum(1, keepdim=True))[:, :, None]).transpose(1, 2)
    gram = left@z
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    coef = torch.cholesky_solve(left@(y-mean_y), torch.linalg.cholesky(gram))
    return torch.cat((mean_y-mean_x@coef, coef), 1)


def _blocks(q, valid):
    """All-object inner ring and a cross-section of the visible domain."""
    center = q.new_tensor([.5, .5])
    radius = (q-center).square().sum(-1)
    a = radius[valid]
    radial = (radius <= torch.quantile(a, .3)) & valid
    mid = q[valid].mean(0)
    spread = q[valid].std(0, unbiased=False)
    axis = spread.argmax()
    d = (q-mid).abs().index_select(-1, axis.view(1)).squeeze(-1)
    band = (d <= torch.quantile(d[valid], .3)) & valid
    return (valid, radial, band)


def _simplex(z):
    """Project each column onto the unit probability simplex."""
    u = z.sort(0, descending=True).values
    n = torch.arange(1, len(u)+1, dtype=u.dtype, device=u.device)[:, None]
    theta = ((u.cumsum(0)-1.)/n).amax(0)
    return (z-theta).clamp_min(0.)


def _residual_gram(errors, weights):
    e = errors*weights.sqrt()[None, :, :, None]
    e = e.permute(3, 0, 1, 2).flatten(2)
    return e@e.transpose(1, 2)


def _fit_mix(gram, iters=96):
    """One prediction stack per output channel, exclusively on held-out rows."""
    risk = gram.diagonal(dim1=-2, dim2=-1)
    idx = risk.argmin(1)
    a = torch.eye(gram.shape[1], dtype=gram.dtype, device=gram.device)[idx].T
    H = gram-gram.mean(1, keepdim=True)
    step = H.abs().sum(-1).amax(1).clamp_min(1.e-14).reciprocal()
    v = a
    for i in range(iters):
        grad = (H@v.T.unsqueeze(-1)).squeeze(-1).T
        z = _simplex(v-grad*step)
        v = z+(z-a)*(i/(i+3.))
        a = z
    return a, risk.T


def _cover(q, mask):
    points = q[mask]
    if len(points) > 2048:
        idx = torch.linspace(0, len(points)-1, 2048, device=q.device).long()
        points = points[idx]
    return points.contiguous()


def _distances(q, support):
    return torch.cat([torch.cdist(p, support).amin(1)
                      for p in q.reshape(-1, 2).split(1024)]).reshape(q.shape[:2])


class Kernel(nn.Module):
    """No-gradient fit. Training rows must represent distinct objects."""

    @torch.no_grad()
    def __init__(self, train):
        super().__init__()
        def keep(k, x):
            self.register_buffer(k, x.detach().contiguous())

        x, mask = train["x"], train["xm"].bool()
        q, weight = train["q"].double(), train["w"].double()
        observed = weight > 0
        y = train["y"].double().masked_fill(~observed[:, :, None], 0.)
        q = q.masked_fill(~observed[:, :, None], 0.)
        if (train["sy"].numel() or not len(q) or not mask.any(1).all() or
                not observed.any(1).all() or not torch.isfinite(y).all() or
                not torch.isfinite(q).all() or not torch.isfinite(weight).all() or
                not torch.isfinite(x[mask]).all() or (weight < 0).any() or y.shape[-1] != 4):
            raise ValueError("expected complete, external-only reference objects")
        v = x[..., 2:][mask].double()
        keep("mu", v.mean(0))
        keep("sd", v.std(0, unbiased=False).clamp_min(1.e-6))
        f = _describe(x, mask, self.mu, self.sd)
        drivers = []
        for j, t in enumerate(f):
            center, sd = t.mean(0), t.std(0, unbiased=False)
            scale = torch.where(sd < 1.e-6*(1.+center.abs()), 0., sd.clamp_min(1.e-6).reciprocal())
            keep(f"center_{j}", center)
            keep(f"scale_{j}", scale)
            keep(f"reference_{j}", _standardize(t, center, scale))
            drivers.append(getattr(self, f"reference_{j}"))
        gram = _grams(drivers, drivers)
        n, l = weight.shape
        if l <= 64 and torch.all(observed) and torch.all(q == q[0]):
            centers = torch.unique(q[0], dim=0)
            cover = centers
        else:
            line = torch.linspace(0., 1., 7, dtype=q.dtype, device=q.device)
            centers = torch.cartesian_prod(line, line)
            cover = _cover(q, observed)
        keep("centers", centers)
        keep("support", cover)
        keep("channels", train["cm"][0].double())
        # Object-only PRESS is the near-support criterion. A distant query
        # uses region holdouts across all objects AND object PRESS.
        folds = []
        for k, hold in enumerate(_blocks(q, observed)):
            use = observed if k == 0 else observed & ~hold
            eligible = use.any(1)
            if k and (not hold.any() or eligible.sum() < 2):
                continue
            if k and eligible.all():
                loo = folds[0][1]
            else:
                loo, precision, offset = _driver_maps(gram, eligible)
            if k == 0:
                keep("precision", precision)
                keep("offset", offset)
            else:
                # Keep evaluations only where a source object remains.
                # Ineligible objects already have zero source mass.
                hold = hold & (eligible.sum()-eligible.long() >= 1)[:, None]
            scores = weight*hold
            if scores.sum() == 0:
                continue
            folds.append((weight*use, loo, scores/scores.sum()))
        # Cap the calibration rows for bounded peak storage. Every eligible
        # reference still contributes to each spatial and driver fit.
        ids = torch.linspace(0, n-1, min(n, 128), device=q.device).long()
        bank = [[] for _ in folds]
        for j, spec in enumerate(SPATIAL):
            phi = _features(q, centers, spec)
            design = torch.cat((torch.ones_like(phi[..., :1]), phi), 2)
            for k, (fit_weight, loo, _) in enumerate(folds):
                coef = _site_fit(phi, y, fit_weight, spec[2])
                if k == 0:
                    keep(f"coef_{j}", coef)
                refs = torch.matmul(loo[:, ids], coef.flatten(1))
                estimated = design[ids][None] @ refs.reshape(len(loo), len(ids), -1, 4)
                bank[k].append((estimated-y[ids][None]).float())
        covariance = [_residual_gram(torch.cat(b), f[2][ids]) for b, f in zip(bank, folds)]
        near, risk = _fit_mix(covariance[0])
        if len(folds) > 1:
            # Keep near evidence when spatial holdouts have too few rows.
            far, blocked_risk = _fit_mix(sum(covariance[1:])+.1*covariance[0])
        else:
            far, blocked_risk = near, risk
        if n == 1:
            near = far = torch.full_like(near, 1./len(near))
        keep("mixture", torch.stack([near, far]).reshape(2, len(SPATIAL), len(DRIVERS), 4))
        keep("risk", torch.stack([risk, blocked_risk]))
        keep("n_calibration_folds", weight.new_tensor(len(folds)))
        if len(cover) > 1:
            d = torch.cdist(cover, cover)
            d.masked_fill_(d < 1.e-6, float("inf"))
            span = d.amin(1).median().clamp(.015, .16)
        else:
            span = weight.new_tensor(.1)
        keep("span", span)

    @torch.no_grad()
    def forward(self, public):
        valid_inputs(public)
        f = _describe(public["x"], public["xm"].bool(), self.mu, self.sd)
        a = [_standardize(x, getattr(self, f"center_{j}"), getattr(self, f"scale_{j}"))
             for j, x in enumerate(f)]
        b = [getattr(self, f"reference_{j}") for j in range(len(f))]
        alpha = _grams(a, b)@self.precision+self.offset[:, None, :]
        # Evaluation weights are not features. This also permits independent
        # query chunks without slicing the scorer's quadrature arrays.
        q = public["q"].double()
        if not torch.isfinite(q).all():
            positive = public["w"] > 0
            if not torch.isfinite(q[positive]).all():
                raise ValueError("nonfinite query location")
            q = q.masked_fill(~positive[..., None], 0.)
        gap = _distances(q, self.support)
        gate = (gap/self.span).clamp(0., 1.)
        out = q.new_zeros((*q.shape[:2], 4))
        for j, spec in enumerate(SPATIAL):
            phi = _features(q, self.centers, spec)
            design = torch.cat((torch.ones_like(phi[..., :1]), phi), 2)
            maps = getattr(self, f"coef_{j}")
            beta = (alpha@maps.flatten(1)).reshape(len(alpha), len(q), -1, 4)
            mix = torch.einsum("wdc,dbfc->wbfc", self.mixture[:, j], beta)
            scores = design[None]@mix
            out += torch.lerp(scores[0], scores[1], gate[..., None])
        return (out*self.channels).float()
