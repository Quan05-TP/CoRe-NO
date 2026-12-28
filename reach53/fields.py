"""Source shifts that cannot be inferred from equation IDs or true simulation time."""
import math
import torch
from .source import draw as original, grid


def physical(layout, n, kind, seed, device='cpu', noise=True):
    # Paired half-replacement by dispersing fronts, heterogeneous vortices,
    # bounded passive scalar and scale-separated internal waves.
    if kind in (0, 2, 3, 5, 7, 8, 11, 13):
        return original(layout, n, kind, seed, device, noise)
    rng = torch.Generator(device=device).manual_seed(seed)
    def norm(count=1):
        return torch.randn(n, count, generator=rng, device=device)
    def un(a=0., b=1.):
        return torch.rand(n, 1, generator=rng, device=device)*(b-a)+a
    def log(a, b):
        return un(math.log(a), math.log(b)).exp()
    def angle():
        return un(-math.pi, math.pi)
    x, y, t = grid(layout, device)[..., None, :].unbind()
    axis = angle()
    q, r = x*axis.cos()+y*axis.sin(), y*axis.cos()-x*axis.sin()
    k = log(.022, .81)
    if kind in (1, 4, 6):
        f = 0.
        for j in range(3 if kind in (1, 6) else 8):
            theta = angle() if j else angle()*.01
            ux = q*theta.cos()+r*theta.sin()
            uy = r*theta.cos()-q*theta.sin()
            radius = log(9., 280.)
            u = (radius - ((ux-radius).square()+uy.square()).sqrt()) if kind==6 else ux
            a = log(.2, 1.3)
            speed = log(.04, 5.)
            phase = u*k*a - t*speed
            depth = phase + norm()*3.
            w = log(.04, .9)
            train = 0.
            for j2 in range(4):
                rate = log(.65, 1.36) if kind != 1 else un(.93, 1.05)
                train = train + norm()*(rate*depth+angle()).cos()
            f = f + norm()*train*torch.exp(-.5*(depth*w).square())
    else:
        # Lagrangian transport under a low-frequency divergence-free field.
        # On each trajectory all positions share the same draw of the flow.
        alpha = log(.012, .62)
        speed = log(.17, 6.8)
        vx, vy = un(-.6, 1.4), norm()*.45
        for j in range(6):
            th = angle()
            rate = log(.25, 1.8)
            arg = (q*th.cos()+r*th.sin())*alpha*rate + angle()
            z = norm()*arg.sin()*.43
            vx = vx - th.sin()*z
            vy = vy + th.cos()*z
        u = q - vx*speed*t
        v = r - vy*speed*t
        f = 0.
        for j in range(18):
            th = angle()
            b = log(.5, 5.)
            phase = (u*th.cos() + v*th.sin()) * (b*k) + angle()
            f = f + norm()*phase.cos() / b**.42
        f = f / 3. + norm()*.52
        if kind in (9, 12, 15):
            f = (f*log(.9, 9.)).tanh()
        if kind in (10, 15):
            # Intermittent plumes are absent from large parts of the field.
            f = f*torch.exp(-.5*((u*log(.02, .28)+norm()).square()+
                                (v*log(.02, .28)+norm()).square()))
        if kind == 14:
            f = f + norm()*r*log(.01, .78) + norm()*un(-2., 2.)
    obs = f[:, :-64].reshape(n, layout.frames, 33)
    if noise:
        jitter = obs[:, :, :23].flatten(1).std(1, keepdim=True) * log(.00001, .035)
        obs = obs + jitter[:, None]*norm(layout.frames*33).reshape_as(obs)
    y = torch.diff(f[:, -64:].reshape(n, 4, 16), dim=1)
    return obs, y, log(.018, 1.8)
