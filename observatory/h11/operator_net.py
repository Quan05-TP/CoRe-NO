"""Low-dimensional coordinate warps and a conditional space-time covariance.

The only input history is five normalized exterior scalar frames. The final
frame is first withheld from the learned conditional kernel and forecast
from the prefix. The forward call uses all five frames for the actual answer.
"""
import torch
from torch import nn


ARMS = ("full", "fixed", "nocheck", "shrink")


def _inverse(matrix, eye):
    # Fixed iteration count for CUDA graphs. SPD ridge and row-norm bound
    # keep the initial error spectral radius below one in exact arithmetic.
    value = eye / matrix.abs().sum(-1, keepdim=True).amax(-2, keepdim=True)
    for _ in range(10):
        value = value @ (2*eye - matrix @ value)
    return value


def _mlp(d, out, width):
    return nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, out))


class Operator(nn.Module):
    """Conservative changes to an analytic two-frame predictor."""

    def __init__(self, name="full"):
        super().__init__()
        if name not in ARMS:
            raise ValueError(name)
        self.name = name
        grid = torch.arange(5., 15.)
        self.register_buffer("dest", torch.cartesian_prod(grid, grid))
        self.register_buffer("time", torch.cat((torch.arange(-3., 1.).repeat_interleave(15),
                                                torch.full((100,), 2.)))[None, :, None])
        self.register_buffer("eye", torch.eye(60))
        keep = (torch.arange(60) < 45).float()
        self.register_buffer("prefix", keep)
        # Learned low-dimensional deformations of physical coordinates. No
        # pre-specified spatial or temporal basis cycles are used.
        self.warp = _mlp(3, 3*5, 32)
        self.context = _mlp(11, 3*6, 24)
        self.offset = nn.Parameter(torch.zeros(3, 6))
        self.length = nn.Parameter(torch.tensor([[0., 0., -.8],
                                                 [1.3, 1.3, -.1],
                                                 [2.2, 2.2, .7]]))
        self.ridge = nn.Parameter(torch.zeros(()))
        self.fuse = _mlp(9, 2, 20)
        if name == "fixed":
            self.context.requires_grad_(False)
        with torch.no_grad():
            self.context[-1].weight.mul_(.3)
            self.context[-1].bias.zero_()
            self.fuse[-1].weight.mul_(.2)
            self.fuse[-1].bias.zero_()

    @staticmethod
    def _context(x, xy):
        # Center and scale again on the prefix so the original normalization
        # (which included the last frame) cancels outside the small-value floor.
        p = x[:, :4]
        p = p - p.mean((1, 2), keepdim=True)
        p = p / p.square().mean((1, 2), keepdim=True).clamp_min(1.e-10).sqrt()
        v = p[:, 1:] - p[:, :-1]
        dv = v[:, 1:] - v[:, :-1]
        amp = torch.cat((v.square().mean(-1), dv.square().mean(-1)), -1)
        moments = torch.stack((p[:, -1], v[:, -1], v[:, -1]*p[:, -1]), 1) @ xy / 15.
        return torch.cat((amp, moments.flatten(1)), -1).asinh()

    def _kernel(self, x, xy):
        # Sample continuous coordinates at 60 exterior increments and the
        # desired future increment y6-y5. The latest exterior increment is t=0.
        n = len(x)
        sites = xy.to(dtype=x.dtype) - 9.5
        raw = self.offset[None].expand(n, -1, -1)
        if self.name != "fixed":
            raw = raw + self.context(self._context(x, sites / 5.)).reshape(n, 3, 6)
        par = raw.tanh()
        velocity = 2.5 * par[:, :, :2]
        widths = (.45 + self.length.exp().clamp_max(30.))[None] * (.6*par[:, :, 2:5]).exp()
        weight = raw[:, :, 5].softmax(-1)
        points = torch.cat((sites.repeat(1, 4, 1), self.dest[None].expand(n,-1,-1)-9.5), 1)
        time = self.time.expand(n, -1, -1)
        base = torch.cat((points/5., time/2.), -1)
        warp = self.warp(base).reshape(n, 160, 3, 5).transpose(1, 2).tanh()
        shift = points[:, None] - velocity[:, :, None]*time[:, None]
        coords = torch.cat((shift, time[:, None].expand(-1,3,-1,-1)), -1)
        feat = coords / widths[:, :, None] + .5*warp[:, :, :, :3]
        # A Gaussian kernel times a learned inner product plus positive constant.
        # Rows can have either sign. The full kernel is positive semidefinite.
        squared = feat.square().sum(-1, keepdim=True)
        distance = squared + squared[:, :, :60].transpose(-1, -2)
        distance = distance - 2*(feat @ feat[:, :, :60].transpose(-1, -2))
        phi = warp[:, :, :, 3:]
        signed = .3 + phi @ phi[:, :, :60].transpose(-1, -2)
        scale = (weight[:, :, None, None]*signed*(-.5*distance.clamp_min(0.)).exp()).sum(1)
        diag = (weight[:, :, None]*(.3+phi[:, :, 60:].square().sum(-1))).sum(1)
        return scale, diag

    def _condition(self, x, xy):
        cov, diag = self._kernel(x, xy)
        obs = cov[:, :60]
        ridge = .04 + .22*self.ridge.sigmoid()
        # Both full and genuinely held-out systems use fixed-size SPD solves.
        prefix = self.prefix
        blind = obs*prefix[None,:,None]*prefix[None,None,:]
        systems = torch.stack((obs, blind), dim=1) + ridge*self.eye
        inverse = _inverse(systems, self.eye)
        link = cov[:, 60:] @ inverse[:, 0]
        probe_link = (obs[:, 45:] @ inverse[:, 1])*prefix
        v = (x[:, 1:] - x[:, :-1]).flatten(1)
        proposal = (link @ v[..., None]).squeeze(-1)
        # Probe only the last held-out increment at the exterior sites.
        probe = (probe_link @ v[..., None]).squeeze(-1)
        measured = v[:, 45:]
        vel = v.square().mean(1).clamp_min(1.e-10).sqrt()
        residual = (probe - measured).square().mean(-1)
        mismatch = residual / (.01 + measured.square().mean(-1))
        align = (probe*measured).mean(1) / (.01+probe.square().mean(1)+measured.square().mean(1))
        variance = (diag - (link*cov[:, 60:]).sum(-1)).clamp_min(0.)
        capture = (1 - variance/diag.clamp_min(.01)).clamp(0., 1.)
        amplification = (link.square().sum(-1)+1.e-7).sqrt()
        return proposal, probe, vel, mismatch, align, variance, capture, amplification

    def _forward(self, z, xy, prior):
        if z.ndim != 3 or z.shape[1:] != (5,15) or prior.shape != (len(z),2,100):
            raise ValueError("expected [B,5,15] histories and [B,2,100] priors")
        if xy.ndim == 2:
            xy = xy[None].expand(len(z),-1,-1)
        if xy.shape != (len(z),15,2):
            raise ValueError("expected [B,15,2] coordinates")
        q,probe,vel,err,align,var,cap,amp = self._condition(z,xy)
        h = vel[:,None] + .025
        mid = prior.mean(1)
        p = prior[:,1] - prior[:,0]
        # Separate the direction introduced by the learned kernel from prior
        # amplitude calibration. The ridge avoids unstable division near zero.
        projection = (p*q).sum(-1,keepdim=True)/(p.square().sum(-1,keepdim=True) + 1.e-6)
        innovation = q - projection*p
        expand = lambda t: t[:,None].expand_as(p)
        e,a = err,align
        if self.name=="nocheck":
            e,a = torch.zeros_like(err),torch.zeros_like(align)
        strength = (p.square().mean(-1,keepdim=True) + 1.e-8).sqrt()/h
        features = torch.stack((expand(e),expand(a),expand(vel),var,cap,amp,
                                p.abs()/h,innovation.abs()/h,strength.expand_as(p)), -1)
        gain = self.fuse(features.asinh())
        shrink = .40*(gain[:,:,0]-1.9).sigmoid()
        reliability = (.04+.96*cap) / (1.+expand(e) + .2*amp)
        gate = .55*(gain[:,:,1]+.25).tanh()*reliability
        if self.name=="shrink":
            gate = gate*0.
        change = (1-shrink)*p + gate*innovation
        prediction = torch.stack((mid-.5*change,mid+.5*change),1)
        risk = h*(.025 + var + .02*amp.square() + .2*expand(err)).sqrt()
        return prediction, dict(risk=risk, mismatch=err, gate=gate, shrink=shrink,
                                probe=probe, capture=cap, amplification=amp,
                                innovation=innovation, proposal=q)

    def forward(self, z, xy, prior):
        return self._forward(z,xy,prior)[0]

    def diagnostics(self, z, xy, prior):
        return self._forward(z,xy,prior)[1]
