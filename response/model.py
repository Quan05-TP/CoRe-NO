"""Paired residual response operator. No target field is an input."""
import torch
from torch import nn
from torch.nn import functional as F
from zero423.baselines import Position, mlp
from .anchors import AnchorTrend
from .trend import SourceTrend


class Cross(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.ff = mlp(width, 2*width, width)

    def forward(self, q, x, valid):
        h = self.norm(q+self.attn(q, x, x, key_padding_mask=~valid,
                                  need_weights=False)[0])
        return h+self.ff(h)


def paired_weights(query, support, ridge=.1):
    """Dual regression on centered reference objects, not individual grid points."""
    center = support.mean(0)
    scale = support.std(0, unbiased=False).clamp_min(.03)
    x = ((support-center)/scale).clamp(-5., 5.)
    q = ((query-center)/scale).clamp(-5., 5.)
    gram = (x@x.T)/x.shape[-1]
    eye = torch.eye(len(x), device=x.device, dtype=x.dtype)
    alpha = torch.linalg.solve(gram+ridge*eye, x@q.T/x.shape[-1])
    return alpha.T-alpha.T.mean(-1, keepdim=True)+1./len(x)


def driver_weights(b, sb, calibrate=False, unpaired=False):
    """A physical-driver kernel with an unpenalized intercept.

    Raw moments retain the relative scale of variations even when the encoder's
    nonlinear features saturate. Nearly constant features have zero leverage.
    """
    def moments(d):
        w = d['xm'].to(d['x'])[...,None]
        n = w.sum(1).clamp_min(1)
        x = d['x']
        mean = (x*w).sum(1)/n
        return torch.cat((mean, (((x-mean[:,None])*w).square().sum(1)/n).sqrt()),1)
    x, z = moments(sb).double(), moments(b).double()
    center = x.mean(0)
    scale = x.std(0, unbiased=False)
    live = scale > 1.e-5*(1+center.abs())
    def project(a):
        return ((a-center)/scale.clamp_min(1.e-5)).clamp(-5.,5.)*live
    x, z = project(x), project(z)
    if unpaired:
        x = x.roll(1,0)
    size = live.sum().clamp_min(1)
    if not calibrate:
        return paired_weights(z, x, .01*size/x.size(1)).to(b['x'])
    # Fixed-design PRESS. The held-out label has zero weight in its own
    # prediction. No query-object labels enter either kernel or the blend.
    labels = b['support'][1]
    q = sb['q']
    phi = torch.cat((torch.ones_like(q[...,:1]),q-.5),-1)
    signature = (phi.transpose(1,2)@(labels*sb['w'][...,None])).flatten(1).double()
    target = signature-signature.mean(0)
    gram = x@x.T/size
    cross = z@x.T/size
    eye = torch.eye(len(x),device=x.device,dtype=x.dtype)
    one = torch.ones_like(gram)/len(x)
    h = eye-one
    # Compare linear and second-order driver contrasts on the same references.
    kernels = torch.stack((gram,gram+.25*gram.square()))
    test = torch.stack((cross,cross+.25*cross.square()))
    inv = torch.linalg.solve(h@kernels@h+.01*eye, h.expand_as(kernels))
    smoother = one+h@kernels@inv
    loo = (eye-smoother)@signature
    loo = loo/(1.-smoother.diagonal(dim1=-2,dim2=-1)).clamp_min(.001)[...,None]
    variance = target.square().sum()
    risk = loo.square().sum((1,2))/variance.clamp_min(1.e-8)
    best = risk.argmin()
    weights = one[:1]+(test-kernels.mean(1,keepdim=True))@inv
    weights = weights.index_select(0,best.reshape(1))[0]
    weights = weights-weights.mean(-1,keepdim=True)+1./len(x)
    blend = torch.where(variance>1.e-8,risk.min()/(risk.min()+.05),risk.new_ones(()))
    return weights.to(b['x']), blend.to(b['x'])


def pair_residual(weights, q, ref_q, ref_w, residual, bandwidth=.12):
    """Map sparse source residuals to target coordinates without query self-attention."""
    # Chunk along objects, rather than constructing a query-by-query covariance.
    total = q.new_zeros((*q.shape[:2], residual.shape[-1]))
    for i in range(0, len(ref_q), 8):
        sl = slice(i, i+8)
        dist = torch.cdist(q[:, None], ref_q[sl][None]).square()
        logits = -dist/(2*bandwidth**2)+ref_w[sl].clamp_min(1.e-15).log()[None, :, None]
        a = logits.masked_fill(ref_w[sl][None, :, None] <= 0, -torch.inf).softmax(-1)
        # Interpolation must reproduce a reference value when a query coincides
        # with an anchor. Away from anchors the smoothing kernel remains active.
        exact = ((q[:,None,:,None]-ref_q[sl][None,:,None]).abs().amax(-1)<1.e-6)
        exact = exact & (ref_w[sl][None,:,None]>0)
        count = exact.sum(-1,keepdim=True)
        a = torch.where(count>0,exact.to(q)/count.clamp_min(1),a)
        total = total+((a@residual[sl][None])*weights[:, sl, None, None]).sum(1)
    return total


class DriverRidge(nn.Module):
    """Closed-form control using only observable moments and reference fields."""
    def __init__(self, press=False):
        super().__init__()
        self.press = press

    def forward(self, b):
        if b.get('support') is None:
            return {'mean':b['q'].new_zeros((*b['q'].shape[:2],4))}
        sb, labels, _ = b['support']
        alpha = driver_weights(b,sb,True)[0] if self.press else driver_weights(b,sb)
        return {'mean':pair_residual(alpha, b['q'],sb['q'],sb['w'],labels)}


class ResponseOperator(nn.Module):
    """A field prior, conditional innovations, and an episode-local residual map."""
    def __init__(self, variant='Response', width=144):
        super().__init__()
        if variant not in {'Response','Direct','NoInnovation','Unpaired','PairTNP'}:
            raise ValueError(variant)
        self.variant = variant
        self.anchor = None
        self.pos = Position(width)
        self.inp = mlp(8+32+4+32, width, width)
        self.reading = mlp(4, 48, width)
        self.sensor = mlp(width+2, 64, 1)
        self.encode = nn.ModuleList(Cross(width) for _ in range(4))
        self.decode = nn.ModuleList(Cross(width) for _ in range(2))
        self.field = mlp(width, width, 4)
        self.key = mlp(width, 64, 48)
        self.response = mlp(width, width, 4)
        self.pool = mlp(width, width, 32)
        self.gate = nn.Parameter(torch.tensor(-1.5))
        self.pair_gate = nn.Parameter(torch.tensor(-.8))
        # A common scalar readout handles both a single instant and time series.
        self.register_buffer('time', torch.linspace(0., 1., 32), persistent=False)

    def fit_anchors(self, train, norm):
        device = next(self.parameters()).device
        self.anchor = AnchorTrend.fit(train, norm, device)
        if self.anchor is None:
            self.anchor = SourceTrend.fit(train, norm, device)

    def _base(self, b):
        x, valid = b['x'], b['xm']
        z = torch.cat((x[..., :2], torch.asinh(x[..., 2:])), -1)
        ctx = torch.cat((b['ctx'], b['tm'].float(), b['cm'].float()), -1)
        h = self.inp(torch.cat((z,ctx[:, None].expand(-1, x.size(1), -1)), -1))
        h = h+self.pos(x[..., :2])
        for block in self.encode:
            h = block(h, h, valid)
        nq = b['q'].size(1)
        y = self.pos(torch.cat((b['q'],b['sx']), 1))
        for block in self.decode:
            y = block(y,h,valid)
        q, s = y[:, :nq], y[:, nq:]
        mu = self.field(q)
        if self.anchor is not None:
            trend, sd = self.anchor(b)
            c = trend.size(-1)
            mu = F.pad(trend+sd*mu[..., :c], (0, 4-c))
        pooled = (self.pool(h)*valid[..., None]).sum(1)/valid.sum(1,keepdim=True)
        return q, s, mu, pooled

    def _measure(self, b, q, s, raw):
        n,k = s.shape[:2]
        # The public interface declares a scalar at each of AR's 32 sites.
        # Other layouts keep the entire time axis.
        steps = b.get('reading_width', 32)
        tm = b['tm'][:, None, :steps]
        raw = raw[..., :steps]
        mask = b['mask'][:, :, None] & tm
        time = self.time[None, None, :steps].expand(n,k,-1)
        basis = torch.stack((time,time.square()), -1)
        pred = self.sensor(torch.cat((s[:, :, None].expand(-1,-1,steps,-1), basis), -1)).squeeze(-1)
        # Never evaluate an unobserved value, including when passed NaN by a caller.
        value = raw.masked_fill(~mask, 0.)
        innov = (value-pred.detach()).masked_fill(~mask,0.)
        valid = mask.any(-1)
        raw_branch = self.variant in ('Direct','PairTNP')
        r = value if raw_branch else innov
        v = self.reading(torch.cat((basis, r[..., None], r.asinh()[..., None]), -1))
        # Center the nonlinear map. A perfectly predicted
        # measurement gives zero innovation, including the bias terms.
        if not raw_branch:
            v = v-self.reading(torch.cat((basis, torch.zeros_like(basis)), -1))
        v = ((v*mask[..., None]).sum(2)/mask.sum(2,keepdim=True).clamp_min(1))
        score = self.key(q)@self.key(s).transpose(-1,-2)/(48**.5)
        score = score.masked_fill(~valid[:, None], -1.e4)
        a = score.softmax(-1)*valid[:, None]
        # Difference from zero response gives an exact null when the mask is empty.
        impact = self.response(q+a@v)-self.response(q)
        correction = impact*self.gate.sigmoid()
        mse = ((value-pred).square()*mask).sum()/mask.sum().clamp_min(1)
        desc = ((s.tanh()*v)*valid[..., None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        return correction, self.pool(desc), mse if not raw_branch else mse*0.

    def _predict(self, b, raw, state):
        q,s,mu,key = state
        if not s.size(1) or self.variant=='NoInnovation':
            return mu, key, mu.new_zeros(())
        delta, obs, mse = self._measure(b,q,s,raw)
        return mu+delta, torch.cat((key,obs),-1), mse

    def _references(self, b):
        if b.get('support') is None:
            return None
        sb, labels, history = b['support']
        prior, ref, _ = self._predict(sb, history, self._base(sb))
        res = (labels-prior.detach())*sb['cm'][:, None]
        if self.variant=='Unpaired':
            ref = ref.roll(1,0)
        return sb, ref, res

    def _condition(self, b, state, references):
        mu, query, loss = self._predict(b,b['sy'],state)
        if references is not None:
            sb, ref, res = references
            if self.variant=='PairTNP':
                alpha = (F.normalize(query)@F.normalize(ref).T*5.).softmax(-1)
            elif self.variant=='Direct':
                alpha = query.new_full((len(query),len(ref)),1./len(ref))
            else:
                alpha = paired_weights(query,ref)
            gate = self.pair_gate.sigmoid()
            if self.variant in ('Response','Unpaired'):
                physical, blend = driver_weights(b, sb, True, self.variant=='Unpaired')
                # Preserve the common residual mode exactly. Only the
                # object-dependent contrasts interpolate between kernels.
                alpha = (1-gate)*physical+gate*alpha
                mu = mu+pair_residual(alpha,b['q'],sb['q'],sb['w'],res)
                base = pair_residual(physical,b['q'],sb['q'],sb['w'],b['support'][1])
                mu = base+blend*(mu-base)
            else:
                mu = mu+gate*pair_residual(alpha,b['q'],sb['q'],sb['w'],res)
        return {'mean':mu,'aux':.01*loss}

    def forward(self, b):
        return self._condition(b,self._base(b),self._references(b))

    def nested(self, b, sy, masks):
        """Compute identical prior and reference features once for both masks."""
        from atlas.episodes import reveal
        state = self._base(b)
        refs = self._references(b)
        return [self._condition(reveal(b,sy,mask),state,refs) for mask in masks]
