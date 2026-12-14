"""Airfoil adapter for a one-dimensional measurement update in a physics basis.

The inviscid field is a prior. Turbulent viscosity comes from an independent
neural geometry model. No volume labels enter the panel solve.
"""
import math
import torch
if __package__:
    from .observable import observable_update
else:
    from observable import observable_update


def _rot(v):
    return torch.stack((-v[..., 1], v[..., 0]), -1)


def _dot(u, v):
    return (u*v).sum(-1)


def panels(x):
    # AirfRANS adapter gives two sides, each sorted nose to tail.
    a, b = (x[..., :2]*x.new_tensor([8., 4.])).chunk(2, 1)
    upper = a[..., 1].mean(1)[:, None, None] > b[..., 1].mean(1)[:, None, None]
    top, bottom = torch.where(upper, a, b), torch.where(upper, b, a)
    nose, tail = (a[:, :1]+b[:, :1])/2, (a[:, -1:]+b[:, -1:])/2
    def nodes(row):
        result = row[:, 2:119:3]
        # Repeated nearest-mesh samples can produce degenerate panels.
        curve = torch.cat((nose, row, tail), 1)
        length = curve.diff(dim=1).norm(dim=-1).cumsum(1)
        arc = torch.cat((length[:, :1]*0, length), 1)
        short = torch.cat((nose, result, tail), 1).diff(dim=1).norm(dim=-1).amin(dim=1) < 1.e-9
        if short.any():
            query = length[:, -1:] * torch.linspace(0., 1., result.shape[1]+2, device=x.device, dtype=x.dtype)[1:-1]
            j = torch.searchsorted(arc, query).clamp(1, arc.shape[1]-1)
            u = arc.gather(1, j-1)
            factor = (query-u)/(arc.gather(1, j)-u).clamp_min(1.e-12)
            k = j[..., None].expand(-1, -1, 2)
            replacement = torch.lerp(curve.gather(1, k-1), curve.gather(1, k), factor[..., None])
            result = torch.where(short[:, None, None], replacement, result)
        return result
    contour = torch.cat((tail, nodes(top).flip(1), nose, nodes(bottom), tail), 1)
    edge = contour.diff(dim=1)
    length = edge.norm(dim=-1)
    if length.min() < 1.e-9:
        raise ValueError('duplicate panel vertices')
    return contour[:, :-1], edge/length[..., None], length


def _influence(p, q, boundary=False):
    start, t, length = p
    n = _rot(t)
    offset = q[:, :, None]-start[:, None]
    x, y = _dot(offset, t[:, None]), _dot(offset, n[:, None])
    l = length[:, None]
    u = ((x.square()+y.square()).clamp_min(1.e-15).log()
         - ((x-l).square()+y.square()).clamp_min(1.e-15).log())/(4*math.pi)
    v = torch.atan2(y*l, x*(x-l)+y.square())/(2*math.pi)
    if boundary:
        # Counterclockwise contour, outward normal is on the right.
        u.diagonal(dim1=1, dim2=2).zero_()
        v.diagonal(dim1=1, dim2=2).fill_(-.5)
    source = u[..., None]*t[:, None]+v[..., None]*n[:, None]
    return source, _rot(source.sum(2))


def _combine(z, s, v, flow):
    base = flow+(z[:, None, :, :1]*s).sum(2)
    deriv = v+(z[:, None, :, 1:]*s).sum(2)
    return base, deriv


def solve(x):
    """Solve impermeability and recover the single circulation mode."""
    p = panels(x)
    start, t, length = p
    center = start + .5*length[..., None]*t
    n = -_rot(t)
    flow = x[:, :1, 3:5]
    speed = flow.norm(dim=-1, keepdim=True)
    if speed.min() <= 0.:
        raise ValueError('expected nonzero physical inflow')
    flow = flow/speed
    s, v = _influence(p, center, True)
    lhs = _dot(s, n[:, :, None])
    rhs = -torch.stack((_dot(flow, n), _dot(v, n)), -1)
    z = torch.linalg.solve(lhs, rhs)
    a, d = _combine(z, s, v, flow)
    def trailing(w):
        return _dot(w, t)[:, [0, -1]].sum(1)
    denom = trailing(d)
    gamma = (-trailing(a)*denom/(denom.square()+1.e-10)).clamp(-.65, .65)
    # A fixed linearization of Bernoulli. Discard the unobservable pressure gauge.
    u = a+gamma[:, None, None]*d
    taps = x[:, 7::15]
    idx = torch.cdist(taps[..., :2]*x.new_tensor([8., 4.]), center).argmin(2)
    expected = ((1.-_dot(u, u))*.5).gather(1, idx)
    jac = -_dot(u, d).gather(1, idx)
    residual = taps[..., 8]/speed[:, 0].square()-expected
    mask = taps[..., 7]
    def update(r, visible):
        basis = jac[..., None]
        delta = observable_update(r, basis, precision=visible, nuisance=torch.ones_like(basis),
                                  ridge=.5)
        return delta[:, 0].clamp(-.2, .2)
    return p, z, speed, flow, torch.stack((gamma, gamma+update(residual, mask),
                    gamma+update(residual.roll(4, 1), mask*mask.roll(4, 1))), 1)


def predict(solution, q):
    """Physical velocity and kinematic pressure for zero, real and shifted innovations."""
    p, z, speed, flow, gammas = solution
    s, v = _influence(p, q*q.new_tensor([8., 4.]))
    a, d = _combine(z, s, v, flow)
    u = a[:, None]+gammas[:, :, None, None]*d[:, None]
    # Cap the speed near polygon corners. The model has no boundary layer.
    u = u/(u.norm(dim=-1, keepdim=True)/3.).clamp_min(1.)
    pressure = .5*(1.-u.square().sum(-1, keepdim=True))*speed[:, None].square()
    return torch.cat((u*speed[:, None], pressure), -1)
