"""Frozen support and prediction-space guard for external-response protocols.

Only the permitted source training observations, the correction's grouped OOF
residuals and the fitted experts are used. This controls the cost of departing
from Direct in prediction space. It does not bound Direct's own target error.
"""
import torch


def _keep(t):
    """One for t <= 0, zero for t >= 1, cubic transition."""
    u = (1.-t).clamp(0., 1.)
    return u.square()*(3.-2.*u)


class Guard:
    """Inference wrapper for a frozen, calibrated universal.fit.Field."""

    @torch.no_grad()
    def __init__(self, field):
        self.model = field
        self.tr, self.device = field.tr, field.device
        self.mu, self.scale = field.mu, field.scale
        tr = self.tr
        if tr.task not in ('CH', 'AR', 'AA', 'AG') or tr.name != 'train':
            raise ValueError('expected a source training view with response inputs')
        if field.fixed != (tr.task == 'CH') or not hasattr(field, 'weights'):
            raise ValueError('unexpected source layout or missing calibration')
        if any(field.nets[k].training for k in ('MIMO', 'Direct', 'Anchor', 'Correction')):
            raise ValueError('restore frozen experts in eval mode first')
        net = field.nets['Correction']
        if net.shifted:
            raise ValueError('expected unshifted responses')

        # Each token/coordinate has its own support. Do not pool the actuator
        # positions or the times, and never include the response in this box.
        source = torch.as_tensor(tr.observations(slice(None)), dtype=torch.float32)
        lo, hi = torch.aminmax(source[..., :-1], dim=0)
        self.lo, self.hi = lo.to(self.device), hi.to(self.device)
        self.tol = 1.e-5*torch.maximum(self.lo.abs(), self.hi.abs()).clamp_min(1.)
        self.span = (self.hi-self.lo).clamp_min(self.tol)

        # held is indexed by source row and contains a held-group-out forecast.
        # Calling expected() on source inputs in eval mode would leak in-fold
        # predictions into this scale estimate. Use the saved OOF values instead.
        observed = source.index_select(1, net.ids.cpu())[..., -1].to(self.device)
        if observed.shape != net.held.shape:
            raise ValueError('checkpoint and training layout differ')
        peaks = ((observed-net.held)/net.rms).abs().amax(1)
        self.reference = torch.quantile(peaks.cpu(), .99).clamp_min(1.).to(self.device)
        if not torch.isfinite(self.reference) or not (self.scale > 0).all():
            raise ValueError('invalid source scales')

    @torch.no_grad()
    def monitor(self, x):
        """Per-case vectors. A gate of zero selects unextended Direct.

        driver measures maximum box overshoot in full source ranges.
        innovation is the peak absolute standardized reading residual divided
        by the 99th percentile of source OOF peaks (floor one residual RMS).
        """
        d = x[..., :-1]
        excess = torch.maximum(self.lo-d, d-self.hi) - self.tol
        driver = (excess/self.span).flatten(1).amax(1).clamp_min(0.)
        net = self.model.nets['Correction']
        # Identical matrix shapes per forecast even if the scoring batch changes.
        forecast = torch.cat([net.expected(row) for row in x.split(1)])
        r = (x.index_select(1, net.ids)[..., -1]-forecast)/net.rms
        innovation = r.abs().amax(1)/self.reference
        gate = _keep(torch.maximum(driver/.25, innovation-1.))
        return dict(driver=driver, innovation=innovation, gate=gate)

    @staticmethod
    def _clip(unified, direct, anchor):
        # All three are in the SAME standardized output space. In physical
        # units radius = min(source SD, .25*source SD + |Direct - Anchor|).
        # No query-set statistic and no conversion of the sign of either field.
        radius = (.25+(direct-anchor).abs()).clamp_max(1.)
        return torch.clamp(unified, min=direct-radius, max=direct+radius)

    @torch.no_grad()
    def fields(self, x, q):
        m = self.model
        probes = m.at[None].expand(len(x), -1, -1) if m.fixed else q
        stack = m.stack(x, probes)

        def combine(key):
            y = (stack*m.weights[key]).sum(-1)
            return m.ext.at(q, y) if m.fixed else y

        def dense(name):
            if m.fixed:
                return m.nets[name](x, q)
            return stack[..., m.keys.index(name)]

        unified, blind = combine('risk'), combine('blind')
        direct, anchor = dense('Direct'), dense('Anchor')
        clipped = self._clip(unified, direct, anchor)
        status = self.monitor(x)

        def interpolate(weight):
            return torch.lerp(direct, clipped, weight[:, None, None])

        return dict(Unified=unified, Blind=blind, Direct=direct, Anchor=anchor,
                    Guarded=interpolate(status['gate']), Clipped=clipped,
                    DriverGate=interpolate(_keep(status['driver']/.25)))
