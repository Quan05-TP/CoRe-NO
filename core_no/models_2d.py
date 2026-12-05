"""2D CoRe-NO v3.3: Triangular C1 Diffeomorphism Neural Operator, 2D Conservation Gauge,
Anchored Epinet Probes, Fair 2D Baselines, and Single-Switch 2D Ablations.

Key mathematical properties (Theorem 4):
  1. Lower-triangular C1 rational-quadratic spline flow:
       Phi(x, y) = (phi_x(x), phi_y(y | x)) in [0, 1]^2
     with strictly positive Jacobian determinant det(D Phi) = d(phi_x)/dx * d(phi_y)/dy > 0
     everywhere and exact closed-form analytic inverse Phi^{-1}(xi, eta).
  2. Convex blend Phi_eff = (1 - lam) * id + lam * Phi_0 remains a strict lower-triangular
     C1 diffeomorphism for all lam in [0, 1].
  3. Exact 2D weighted orthogonal conservation projection:
       <u, 1>_{w_2d} == <p, 1>_{w_2d} + lam * F  (F == 0 on closed 2D PDEs -> <1e-15 fp64).
  4. Deterministic subspace + anchored randomized-prior Epinet 2D probes + Theorem-2-safe
     minimax risk shrinkage gate (gamma1 > 0 strictly -> exact far-OOD physics fallback).
  5. Zero-bias 2D tangential-normal gauge disentanglement (Proposition 1).
"""
from __future__ import annotations
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import LAMBDA_ACT, PhysicsAttention1DBlock, bounded_simplex_grid, spline_coordinates
from .support_gate import (
    RegularizedMahalanobisSupportGate,
    SafeInvariantStaticEncoder,
    james_stein_gate,
)


def quadrature_weights_2d(
    H: int, W: int, *, cell_centered: bool = True, device=None, dtype=torch.float32
) -> torch.Tensor:
    """Normalized 2D quadrature weights of shape (1, 1, H, W) summing strictly to 1."""
    if cell_centered:
        return torch.full((1, 1, H, W), 1.0 / float(H * W), device=device, dtype=dtype)
    wy = torch.ones(H, device=device, dtype=dtype)
    wy[0] = wy[-1] = 0.5
    wy = wy / wy.sum()
    wx = torch.ones(W, device=device, dtype=dtype)
    wx[0] = wx[-1] = 0.5
    wx = wx / wx.sum()
    return (wy[:, None] * wx[None, :]).view(1, 1, H, W)


def _interp_y_logits(y_table: torch.Tensor, x_coords: torch.Tensor) -> torch.Tensor:
    """Global C^1 Monotone Fritsch-Carlson PCHIP Cubic Hermite interpolation of conditional y-knot logits along x in [0, 1].
    y_table: (B, Kc, ny-1), x_coords: (B, Wq) -> returns (B, Wq, ny-1).
    Guarantees continuous value AND continuous dL/dx across every interior control seam x_j,
    zero cubic overshoot on extreme OOD, and global C^1 diffeomorphism Phi(x, y) = (phi_x(x), phi_y(y | x)).
    """
    B, Kc, ny_m1 = y_table.shape
    d_sec = y_table[:, 1:] - y_table[:, :-1]  # (B, Kc-1, ny-1)
    m = torch.zeros_like(y_table)
    m[:, 0] = d_sec[:, 0]
    m[:, -1] = d_sec[:, -1]
    if Kc > 2:
        d_l, d_r = d_sec[:, :-1], d_sec[:, 1:]
        same = (d_l * d_r) > 0.0
        s = d_l + d_r
        denom = s.abs().clamp_min(1e-12) * torch.where(s >= 0.0, 1.0, -1.0)
        m[:, 1:-1] = torch.where(same, 2.0 * d_l * d_r / denom, torch.zeros_like(d_l))
    pos = x_coords.clamp(0.0, 1.0) * (Kc - 1)
    lo = pos.long().clamp(0, Kc - 2)
    hi = lo + 1
    t = (pos - lo.to(x_coords.dtype)).unsqueeze(-1)
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    idx_lo = lo.unsqueeze(-1).expand(-1, -1, ny_m1)
    idx_hi = hi.unsqueeze(-1).expand(-1, -1, ny_m1)
    return (
        h00 * y_table.gather(1, idx_lo)
        + h10 * m.gather(1, idx_lo)
        + h01 * y_table.gather(1, idx_hi)
        + h11 * m.gather(1, idx_hi)
    )


def triangular_diffeo_2d_grid(
    x_logits: torch.Tensor,        # (B, nx-1)
    y_table: torch.Tensor,         # (B, Kc, ny-1)
    H: int,
    W: int,
    *,
    inverse: bool = False,
    lam: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate 2D triangular C1 diffeomorphism Phi (or analytic inverse Phi^{-1}) on H x W grid.

    Returns (coord_x, coord_y) each of shape (B, H, W) in [0, 1].
    Note: when `inverse=True`, `lam` must be None (evaluates exact proposal inverse Phi_0^{-1}).
    When `inverse=False` and `lam` (B, 1) is supplied, returns convex blend
      (1 - lam) * id + lam * Phi_0(x, y), which remains a strict lower-triangular C1 diffeomorphism.
    """
    B = x_logits.shape[0]
    dev = x_logits.device
    dt = torch.float64 if x_logits.dtype == torch.float64 else torch.float32

    x_knots = bounded_simplex_grid(x_logits)  # (B, nx) in dt
    gx = torch.linspace(0.0, 1.0, W, device=dev, dtype=dt).unsqueeze(0).expand(B, -1)  # (B, W)
    gy = torch.linspace(0.0, 1.0, H, device=dev, dtype=dt).unsqueeze(0).expand(B, -1)  # (B, H)

    if inverse:
        if lam is not None:
            raise ValueError("Analytic inverse is evaluated on ungated proposal Phi_0 (lam=None)")
        x_map = spline_coordinates(x_knots, gx, inverse=True)  # (B, W): x = phi_x^{-1}(xi)
        # Condition y-spline on recovered physical x = phi_x^{-1}(xi)
        y_logits_w = _interp_y_logits(y_table.to(dt), x_map)   # (B, W, ny-1)
        y_knots = bounded_simplex_grid(y_logits_w.reshape(B * W, -1))  # (B*W, ny)
        qy = gy.unsqueeze(1).expand(B, W, H).reshape(B * W, H)
        y_map = spline_coordinates(y_knots, qy, inverse=True).reshape(B, W, H).transpose(1, 2)  # (B, H, W)
        return x_map.unsqueeze(1).expand(B, H, W), y_map

    # Forward evaluation: Phi_0(x, y) = (phi_x(x), phi_y(y | x))
    phi_x = spline_coordinates(x_knots, gx, inverse=False)  # (B, W)
    y_logits_w = _interp_y_logits(y_table.to(dt), gx)       # (B, W, ny-1)
    y_knots = bounded_simplex_grid(y_logits_w.reshape(B * W, -1))  # (B*W, ny)
    qy = gy.unsqueeze(1).expand(B, W, H).reshape(B * W, H)
    phi_y = spline_coordinates(y_knots, qy, inverse=False).reshape(B, W, H).transpose(1, 2)  # (B, H, W)
    phi_x_2d = phi_x.unsqueeze(1).expand(B, H, W)
    if lam is not None:
        l = lam.double().view(B, 1, 1)
        gx_2d = gx.double().unsqueeze(1).expand(B, H, W)
        gy_2d = gy.double().unsqueeze(2).expand(B, H, W)
        phi_x_2d = (gx_2d + l * (phi_x_2d.double() - gx_2d)).to(dt)
        phi_y = (gy_2d + l * (phi_y.double() - gy_2d)).to(dt)
    return phi_x_2d, phi_y


def triangular_diffeo_2d_points(
    x_logits: torch.Tensor,  # (B, nx-1)
    y_table: torch.Tensor,   # (B, Kc, ny-1)
    qx: torch.Tensor,        # (B, M) in [0, 1]
    qy: torch.Tensor,        # (B, M) in [0, 1]
    *,
    inverse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pointwise evaluation of Phi or exact analytic inverse Phi^{-1} at arbitrary (qx, qy)."""
    B, M = qx.shape
    dt = torch.float64 if x_logits.dtype == torch.float64 else torch.float32
    x_knots = bounded_simplex_grid(x_logits)
    qx_d, qy_d = qx.to(dt), qy.to(dt)
    if inverse:
        x_out = spline_coordinates(x_knots, qx_d, inverse=True)
        y_logits_m = _interp_y_logits(y_table.to(dt), x_out)
        y_knots = bounded_simplex_grid(y_logits_m.reshape(B * M, -1))
        y_out = spline_coordinates(y_knots, qy_d.reshape(B * M, 1), inverse=True).reshape(B, M)
        return x_out, y_out
    x_out = spline_coordinates(x_knots, qx_d, inverse=False)
    y_logits_m = _interp_y_logits(y_table.to(dt), qx_d)
    y_knots = bounded_simplex_grid(y_logits_m.reshape(B * M, -1))
    y_out = spline_coordinates(y_knots, qy_d.reshape(B * M, 1), inverse=False).reshape(B, M)
    return x_out, y_out


def sample_2d_field(field: torch.Tensor, coord_x: torch.Tensor, coord_y: torch.Tensor) -> torch.Tensor:
    """Differentiable bilinear sampling of (B, C, H, W) at (coord_x, coord_y) in [0, 1]."""
    grid = torch.stack([coord_x * 2.0 - 1.0, coord_y * 2.0 - 1.0], dim=-1)
    return F.grid_sample(
        field, grid.to(field.dtype), mode="bilinear", padding_mode="border", align_corners=True
    )


class DepthFNO2DBlock(nn.Module):
    """2D Spectral Convolution (FNO-2D) block + learned 5-point 2D discrete Laplacian."""

    def __init__(self, d: int, modes_x: int = 8, modes_y: int = 8, local_laplacian: bool = True):
        super().__init__()
        self.mx = modes_x
        self.my = modes_y
        scale = 0.1 / math.sqrt(d)
        # Keep positive and negative y-frequencies with non-negative x-frequencies (rfft2)
        self.w1_re = nn.Parameter(torch.randn(d, d, modes_y, modes_x) * scale)
        self.w1_im = nn.Parameter(torch.randn(d, d, modes_y, modes_x) * scale)
        self.w2_re = nn.Parameter(torch.randn(d, d, modes_y, modes_x) * scale)
        self.w2_im = nn.Parameter(torch.randn(d, d, modes_y, modes_x) * scale)
        self.lap_weight = nn.Parameter(torch.zeros(1, d, 1, 1)) if local_laplacian else None
        if local_laplacian:
            self.dw3 = nn.Conv2d(d, d, kernel_size=3, padding=1, groups=d, padding_mode="replicate")
            nn.init.normal_(self.dw3.weight, std=0.02 / 3.0)
            nn.init.zeros_(self.dw3.bias)
            self.local_gate = nn.Parameter(torch.full((1, d, 1, 1), 0.1))
        else:
            self.dw3 = self.local_gate = None
        self.pw = nn.Conv2d(d, d, kernel_size=1)
        self.norm = nn.GroupNorm(min(8, d), d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, d, H, W)
        fft_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x.to(fft_dt), norm="ortho")
        my = min(self.my, H // 2)
        mx = min(self.mx, xf.shape[-1])
        out_f = torch.zeros_like(xf)
        w1 = torch.complex(self.w1_re[:, :, :my, :mx].to(fft_dt), self.w1_im[:, :, :my, :mx].to(fft_dt))
        w2 = torch.complex(self.w2_re[:, :, :my, :mx].to(fft_dt), self.w2_im[:, :, :my, :mx].to(fft_dt))
        out_f[:, :, :my, :mx] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :my, :mx], w1)
        out_f[:, :, -my:, :mx] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -my:, :mx], w2)
        spec = torch.fft.irfft2(out_f, s=(H, W), norm="ortho").to(x.dtype)
        if self.lap_weight is not None:
            xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
            lap = xp[:, :, 2:, 1:-1] + xp[:, :, :-2, 1:-1] + xp[:, :, 1:-1, 2:] + xp[:, :, 1:-1, :-2] - 4.0 * x
            spec = spec + self.lap_weight * lap + self.local_gate.tanh() * self.dw3(x)
        return self.norm(x + F.gelu(spec + self.pw(x)))


class PhysicsAttention2DBlock(nn.Module):
    """2D wrapper around linear-complexity Physics-Attention (G physical slices over H*W canonical tokens)."""

    def __init__(self, d: int, n_slices: int = 24, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.blk = PhysicsAttention1DBlock(d, n_slices=n_slices, n_heads=n_heads, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tok = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        out = self.blk(tok)
        return out.reshape(B, H, W, C).permute(0, 3, 1, 2)


class _SpatialSummaryEncoder(nn.Module):
    """Lightweight CNN encoder turning coarse 2D fields (u0, prior) into global context."""

    def __init__(self, in_ch: int, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, d // 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(d // 2, d, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(4 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CoReNO2D(nn.Module):
    """2D Conservation-Consistent Triangular-Pullback Neural Operator with Epinet Risk Shrinkage."""

    def __init__(
        self,
        static_dim: int,
        support_dim: int,
        phys_ch: int = 4,
        out_ch: int = 1,
        d: int = 48,
        grid_size: int = 32,
        n_knots: int = 12,
        n_cond_x: int = 8,
        u_scale: float = 1.0,
        u_shift: float = 1.0,
        M_mean: float = 2.0,
        M_shape: float = 4.0,
        *,
        conserved_zero_moment: bool = True,
        cell_centered: bool = True,
        use_warp: bool = True,
        use_ortho_proj: bool = True,
        use_support_gate: bool = True,
        static_gate: bool = False,
        fixed_lambda_one: bool = False,
        use_action_loss: bool = True,
        gamma0: float = 0.0625,
        gamma1: float = 0.0025,
        support_eta: float = 0.05,
        support_quantile: float = 0.95,
        support_beta: float = 0.35,
    ):
        super().__init__()
        self.d = d
        self.out_ch = out_ch
        self.grid_size = grid_size
        self.n_knots = n_knots
        self.n_cond_x = n_cond_x
        self.u_scale = float(u_scale)
        self.u_shift = float(u_shift)
        self.M_mean = float(M_mean)
        self.M_shape = float(M_shape)
        self.conserved_zero_moment = bool(conserved_zero_moment)
        self.cell_centered = bool(cell_centered)
        self.use_warp = bool(use_warp)
        self.use_ortho_proj = bool(use_ortho_proj)
        self.use_support_gate = bool(use_support_gate)
        self.static_gate = bool(static_gate)
        self.fixed_lambda_one = bool(fixed_lambda_one)
        self.use_action_loss = bool(use_action_loss)
        if gamma0 < 0 or gamma1 <= 0:
            raise ValueError("Risk coefficients require gamma0 >= 0 and gamma1 > 0")

        self.register_buffer("risk_coefficients", torch.tensor([gamma0, gamma1], dtype=torch.float64))
        self.register_buffer("tau_mult", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("var_floor_mult", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("train_epist_median", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("train_residual_mse", torch.tensor(1.0))

        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        self.support_gate = RegularizedMahalanobisSupportGate(
            dim=support_dim, eta=support_eta, quantile=support_quantile, beta=support_beta, mode="radius"
        )
        self.field_enc = _SpatialSummaryEncoder(phys_ch + out_ch, d)
        ctx_dim = 2 * d

        # Regularized triangular 2D global C^1 spline parameter heads (zero-init -> exact identity at step 0!)
        self.warp_x_head = nn.Sequential(
            nn.Linear(ctx_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.10), nn.Linear(d, n_knots - 1)
        )
        self.warp_y_head = nn.Sequential(
            nn.Linear(ctx_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.10), nn.Linear(d, n_cond_x * (n_knots - 1))
        )
        nn.init.zeros_(self.warp_x_head[-1].weight)
        nn.init.zeros_(self.warp_x_head[-1].bias)
        nn.init.zeros_(self.warp_y_head[-1].weight)
        nn.init.zeros_(self.warp_y_head[-1].bias)

        # Pure canonical 2D Physics-Attention + Spectral hybrid operator backbone (~220K params, ZERO coordinate mixing!)
        # Local features: [x, y, phi_x, phi_y, warped_norm(out_ch), pulled_phys(phys_ch), pulled_u0(out_ch)]
        raw_local_ch = 4 + 2 * out_ch + phys_ch
        self.lift = nn.Conv2d(ctx_dim + raw_local_ch, d, kernel_size=1)
        modes = min(4, grid_size // 2)
        self.blocks = nn.Sequential(
            PhysicsAttention2DBlock(d, n_slices=24, n_heads=4, dropout=0.05),
            DepthFNO2DBlock(d, modes_x=modes, modes_y=modes, local_laplacian=True),
            PhysicsAttention2DBlock(d, n_slices=24, n_heads=4, dropout=0.05),
        )

        # 4 Deterministic-Subspace + Anchored Randomized-Prior Epinet 2D probes (pure canonical!)
        self.probes = nn.ModuleList(nn.Conv2d(d, out_ch, kernel_size=1) for _ in range(4))
        for p in self.probes:
            nn.init.normal_(p.weight, std=0.06 / math.sqrt(d))
            nn.init.zeros_(p.bias)
        masks = torch.ones(4, d)
        chunk = max(1, d // 8)
        for m in range(4):
            lo, hi = m * chunk, min(d, (m + 1) * chunk)
            if hi > lo and (d - (hi - lo)) > 0:
                masks[m, lo:hi] = 0.0
                masks[m] *= float(d) / float(d - (hi - lo))
        self.register_buffer("probe_masks", masks)

        self.prior_scale = 0.04
        self.prior_probes = nn.ModuleList([
            nn.Sequential(nn.Conv2d(raw_local_ch, 12, 1), nn.Tanh(), nn.Conv2d(12, out_ch, 1))
            for _ in range(4)
        ])
        for p_net in self.prior_probes:
            for layer in p_net:
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, std=1.0 / math.sqrt(layer.in_channels))
                    nn.init.normal_(layer.bias, std=0.1)
            for param in p_net.parameters():
                param.requires_grad_(False)

        # Active Sobolev-damped 2D continuous refinement head (non-zero step-0 gradient on BOTH head & gate!)
        self.n_modes_cont = 4  # 4x4 sin/cos tensor modes -> 64 coeffs per channel
        self.coord_head = nn.Linear(ctx_dim, out_ch * 4 * self.n_modes_cont * self.n_modes_cont)
        self.cont_gate = nn.Parameter(torch.tensor(0.1))
        nn.init.normal_(self.coord_head.weight, std=0.03 / math.sqrt(ctx_dim))
        nn.init.zeros_(self.coord_head.bias)

        # Open-flux mean head (unused when conserved_zero_moment=True)
        self.mean_head = nn.Sequential(nn.Linear(ctx_dim + d + 2 * out_ch, d), nn.GELU(), nn.Linear(d, out_ch))
        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)

    @property
    def lambda_act(self) -> float:
        return LAMBDA_ACT if self.use_action_loss else 0.0

    @torch.no_grad()
    def fit_support_and_stats(self, static_train: torch.Tensor, support_train: torch.Tensor, beta=None) -> dict:
        self.static_enc.fit_stats(static_train)
        return self.support_gate.fit(support_train, beta=beta)

    @torch.no_grad()
    def fit_residual_scale(self, prior_grid: torch.Tensor, y_grid: torch.Tensor):
        scale = (prior_grid - y_grid).square().mean()
        self.train_residual_mse.copy_(scale.clamp_min(1e-10))

    @torch.no_grad()
    def fit_epistemic_baseline(self, v_train: torch.Tensor):
        """Record training-fold median epistemic probe variance (strictly training-only)."""
        v = v_train.detach().to(torch.float64).reshape(-1)
        v = v[torch.isfinite(v)]
        if v.numel() > 0:
            self.train_epist_median.copy_(v.median().clamp_min(0.0))

    def _continuous_2d(self, ctx: torch.Tensor, xi: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        """Sobolev-damped smooth 2D continuous basis evaluated at arbitrary (xi, eta): (B, Hq, Wq)."""
        B, Hq, Wq = xi.shape
        dt = xi.dtype
        nm = self.n_modes_cont
        k = torch.arange(1, nm + 1, device=xi.device, dtype=dt) * math.pi
        decay = 1.0 / (k[:, None].square() + k[None, :].square())  # Sobolev H^1 1/(kx^2 + ky^2)
        coeff = self.coord_head(ctx).to(dt).tanh() * (self.M_shape / 16.0)
        coeff = coeff.view(B, self.out_ch, 4, nm, nm) * decay.view(1, 1, 1, nm, nm)

        ax = xi.unsqueeze(-1) * k  # (B, Hq, Wq, nm)
        ay = eta.unsqueeze(-1) * k
        sx, cx = ax.sin(), ax.cos()
        sy, cy = ay.sin(), ay.cos()
        # Four separable tensor products: ss, sc, cs, cc
        out = (
            torch.einsum("bxyi,bxyj,bcij->bcxy", sx, sy, coeff[:, :, 0])
            + torch.einsum("bxyi,bxyj,bcij->bcxy", sx, cy, coeff[:, :, 1])
            + torch.einsum("bxyi,bxyj,bcij->bcxy", cx, sy, coeff[:, :, 2])
            + torch.einsum("bxyi,bxyj,bcij->bcxy", cx, cy, coeff[:, :, 3])
        )
        return out * self.cont_gate.to(dt).tanh()

    def forward(
        self,
        u0_grid: torch.Tensor,         # (B, out_ch, H, W) strictly coarse IC
        phys_grid: torch.Tensor,       # (B, phys_ch, H, W), first out_ch = raw u_phys
        static_inv: torch.Tensor,      # (B, static_dim)
        support_vec: Optional[torch.Tensor] = None,  # (B, support_dim)
        query_shape: Optional[Tuple[int, int]] = None,
        coarse_interp_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, _, H, W = u0_grid.shape
        dev = u0_grid.device
        dt = torch.float64 if u0_grid.dtype == torch.float64 else torch.float32

        prior = phys_grid[:, : self.out_ch].to(dt)
        u0_norm = (u0_grid.to(dt) - self.u_shift) / self.u_scale
        phys_norm = torch.cat(
            [(prior - self.u_shift) / self.u_scale, phys_grid[:, self.out_ch :].to(dt)], dim=1
        )
        f_ctx = self.field_enc(torch.cat([phys_norm, u0_norm], dim=1).to(static_inv.dtype))
        s_ctx = self.static_enc(static_inv)
        ctx = torch.cat([f_ctx, s_ctx], dim=-1)  # (B, 2d)

        w2d = quadrature_weights_2d(H, W, cell_centered=self.cell_centered, device=dev, dtype=dt)
        gx = torch.linspace(0.0, 1.0, W, device=dev, dtype=dt).view(1, 1, W).expand(B, H, W)
        gy = torch.linspace(0.0, 1.0, H, device=dev, dtype=dt).view(1, H, 1).expand(B, H, W)

        # 1. Triangular 2D C1 spline proposal Phi_0 and analytic inverse Phi_0^{-1}
        # Support-envelope contraction: smoothly damps 2D warp logits toward identity outside training support (dM > tau)
        # while keeping Phi_0^{-1}(Phi_0(x,y)) == (x,y) identically at all radii!
        if self.use_warp:
            x_logits = self.warp_x_head(ctx).to(dt)
            y_table = self.warp_y_head(ctx).to(dt).view(B, self.n_cond_x, self.n_knots - 1)
            if self.use_support_gate and support_vec is not None and not self.fixed_lambda_one and not self.static_gate and self.support_gate._fitted:
                tau_w = self.support_gate.tau.sqrt() * self.tau_mult.to(self.support_gate.tau.dtype)
                exc_w = (self.support_gate.mahalanobis_sq(support_vec).sqrt() - tau_w).relu().to(dt)
                w_env = torch.exp(-0.5 * exc_w.square())
                x_logits = x_logits * w_env
                y_table = y_table * w_env.unsqueeze(-1)
            phi_x0, phi_y0 = triangular_diffeo_2d_grid(x_logits, y_table, H, W, inverse=False)
            inv_x0, inv_y0 = triangular_diffeo_2d_grid(x_logits, y_table, H, W, inverse=True)
        else:
            x_logits = y_table = None
            phi_x0, phi_y0 = gx, gy
            inv_x0, inv_y0 = gx, gy

        # 2. Pull back physical prior and IC to canonical 2D coordinates via exact Phi_0^{-1}
        warped_prop = sample_2d_field(prior, phi_x0, phi_y0) if self.use_warp else prior
        pulled_phys = sample_2d_field(phys_norm, inv_x0, inv_y0) if self.use_warp else phys_norm
        pulled_u0 = sample_2d_field(u0_norm, inv_x0, inv_y0) if self.use_warp else u0_norm

        raw_local = torch.cat(
            [
                gx.unsqueeze(1),
                gy.unsqueeze(1),
                phi_x0.unsqueeze(1),
                phi_y0.unsqueeze(1),
                (warped_prop - self.u_shift) / self.u_scale,
                pulled_phys,
                pulled_u0,
            ],
            dim=1,
        ).to(ctx.dtype)

        ctx_map = ctx.view(B, -1, 1, 1).expand(-1, -1, H, W)
        z = self.blocks(self.lift(torch.cat([ctx_map, raw_local], dim=1)))  # (B, d, H, W)

        # 3. Four deterministic-subspace + pre-saturation centered Epinet 2D probes (pure canonical!)
        base_list, anchor_list = [], []
        raw_det = raw_local.detach()
        for m, (head, p_net) in enumerate(zip(self.probes, self.prior_probes)):
            zm = z * self.probe_masks[m].view(1, self.d, 1, 1).to(z.dtype)
            if self.training:
                zm = F.dropout2d(zm, 0.05, True)
            base_list.append(head(zm))
            with torch.no_grad():
                anchor_list.append(p_net(raw_det) * self.prior_scale)
        base_all = torch.stack(base_list, dim=1).to(dt)
        anchor_all = torch.stack(anchor_list, dim=1).to(dt)
        anchor_centered = anchor_all - anchor_all.mean(dim=1, keepdim=True)
        probes_canon = self.M_shape * (self.u_scale / self.M_shape * (base_all + anchor_centered)).tanh()

        # 4. Push forward unshrunk proposals on Phi_0 to estimate signal S and epistemic variance v
        cont_prop = self._continuous_2d(ctx, phi_x0, phi_y0)  # (B, C, H, W)
        if self.use_warp:
            p_flat = probes_canon.reshape(B * 4, self.out_ch, H, W)
            px_rep = phi_x0.unsqueeze(1).expand(B, 4, H, W).reshape(B * 4, H, W)
            py_rep = phi_y0.unsqueeze(1).expand(B, 4, H, W).reshape(B * 4, H, W)
            probe_prop = sample_2d_field(p_flat, px_rep, py_rep).reshape(B, 4, self.out_ch, H, W) + cont_prop.unsqueeze(1)
        else:
            probe_prop = probes_canon + cont_prop.unsqueeze(1)
        res_prop = probe_prop.mean(dim=1)  # (B, C, H, W)

        variance = ((probe_prop - res_prop.unsqueeze(1)).square() * w2d.unsqueeze(1)).sum(dim=(-3, -2, -1)).mean(dim=1, keepdim=True)
        signal = (res_prop.square() * w2d).sum(dim=(-3, -2, -1)).unsqueeze(-1)

        # 5. Minimax scalar shrinkage gate lambda_JS(x) in (0, 1]
        lam = torch.ones_like(signal)
        if self.use_support_gate and support_vec is not None and not self.fixed_lambda_one:
            if self.static_gate:
                lam = self.support_gate(support_vec).to(dt)
            else:
                tau_eff = self.support_gate.tau.sqrt() * self.tau_mult.to(self.support_gate.tau.dtype)
                excess = (
                    (self.support_gate.mahalanobis_sq(support_vec).sqrt() - tau_eff).relu()
                    if self.support_gate._fitted
                    else 0.0
                )
                v_floor = (self.var_floor_mult * self.train_epist_median).to(dt)
                lam = james_stein_gate(signal, variance, excess, self.train_residual_mse, *self.risk_coefficients.unbind(), var_floor=v_floor)

        # 6. Apply effective lower-triangular global C^1 diffeomorphism Phi_eff = (1 - lam)*id + lam*Phi_0
        if self.use_warp and self.use_support_gate and support_vec is not None:
            phi_x, phi_y = triangular_diffeo_2d_grid(x_logits, y_table, H, W, inverse=False, lam=lam)
            warped = sample_2d_field(prior, phi_x, phi_y)
            residual = sample_2d_field(probes_canon.mean(dim=1), phi_x, phi_y) + self._continuous_2d(ctx, phi_x, phi_y)
        else:
            phi_x, phi_y = phi_x0, phi_y0
            warped, residual = warped_prop, res_prop

        # 7. Exact 2D Weighted Orthogonal Conservation-Flux Decomposition (Theorem 4)
        prior_mean = (prior * w2d).sum(dim=(-2, -1), keepdim=True)      # (B, C, 1, 1)
        warped_mean = (warped * w2d).sum(dim=(-2, -1), keepdim=True)
        raw_mean = (residual * w2d).sum(dim=(-2, -1), keepdim=True)
        lam4 = lam.view(B, 1, 1, 1)

        if self.conserved_zero_moment:
            flux = torch.zeros_like(raw_mean)
        else:
            pooled = (sample_2d_field(z.to(dt), phi_x, phi_y) * w2d).sum(dim=(-2, -1))
            flux_in = torch.cat(
                [ctx, pooled.to(ctx.dtype), (prior_mean.flatten(1) / self.u_scale).to(ctx.dtype), (warped_mean.flatten(1) / self.u_scale).to(ctx.dtype)],
                dim=-1,
            )
            dc_base = raw_mean + (warped_mean - prior_mean)
            flux = self.M_mean * ((dc_base + self.mean_head(flux_in).to(dt).view(B, self.out_ch, 1, 1)) / self.M_mean).tanh()

        mean = prior_mean + lam4 * flux
        center = (warped_mean + lam4 * raw_mean) if self.use_ortho_proj else prior_mean
        psi = warped + lam4 * residual - center
        u_grid = mean + psi

        # 8. Zero-bias 2D tangential-normal gauge disentanglement
        delta_p = warped_prop - prior
        dp_norm2 = (delta_p.square() * w2d).sum(dim=(-3, -2, -1))
        r_norm2 = (res_prop.square() * w2d).sum(dim=(-3, -2, -1))
        ip_dp_r = (delta_p * res_prop * w2d).sum(dim=(-3, -2, -1))
        gauge_ortho = ip_dp_r.square() / (dp_norm2 * r_norm2 + 1e-8)
        disp_x = phi_x0 - gx
        disp_y = phi_y0 - gy
        gauge_warp = (
            ((disp_x.square() + disp_y.square()).unsqueeze(1) * w2d).sum(dim=(-3, -2, -1))
            + 0.50 * (disp_x.diff(dim=-1).square().mean(dim=(-2, -1)) + disp_y.diff(dim=-2).square().mean(dim=(-2, -1)))
        )

        out = dict(
            u_grid=u_grid,
            u_query=u_grid,
            u_bar=mean.squeeze(-1).squeeze(-1),
            psi_grid=psi,
            phi_x=phi_x,
            phi_y=phi_y,
            phi_x0=phi_x0,
            phi_y0=phi_y0,
            lambda_sup=lam[:, 0],
            delta_flux=flux.squeeze(-1).squeeze(-1),
            v_epist=variance[:, 0],
            signal_energy=signal[:, 0],
            gauge_ortho=gauge_ortho,
            gauge_warp=gauge_warp,
            train_residual_mse=self.train_residual_mse.to(dt),
            use_action_loss=self.use_action_loss,
        )

        # 9. Zero-shot high-resolution 2D query readout (e.g., 32x32 -> 128x128)
        if query_shape is not None and tuple(query_shape) != (H, W):
            Hq, Wq = int(query_shape[0]), int(query_shape[1])
            if coarse_interp_only:
                out["u_query"] = F.interpolate(u_grid, size=(Hq, Wq), mode="bilinear", align_corners=True)
            else:
                if self.use_warp:
                    qx, qy = triangular_diffeo_2d_grid(x_logits, y_table, Hq, Wq, inverse=False, lam=lam)
                else:
                    qx = torch.linspace(0.0, 1.0, Wq, device=dev, dtype=dt).view(1, 1, Wq).expand(B, Hq, Wq)
                    qy = torch.linspace(0.0, 1.0, Hq, device=dev, dtype=dt).view(1, Hq, 1).expand(B, Hq, Wq)
                warped_q = sample_2d_field(prior, qx, qy)
                res_q = sample_2d_field(probes_canon.mean(dim=1), qx, qy) + self._continuous_2d(ctx, qx, qy)
                raw_q = mean + (warped_q + lam4 * res_q - center)
                if self.use_ortho_proj:
                    # Preserve exact discrete conservation on the high-res target quadrature grid as well!
                    w_hi = quadrature_weights_2d(Hq, Wq, cell_centered=self.cell_centered, device=dev, dtype=dt)
                    raw_q = raw_q - (raw_q * w_hi).sum(dim=(-2, -1), keepdim=True) + mean
                out["u_query"] = raw_q

        if self.training:
            # Per-probe supervised fields for Epinet prior cancellation on training manifold
            p_fields = mean.detach().unsqueeze(1) + (
                warped.detach().unsqueeze(1) + lam4.detach().unsqueeze(1) * probe_prop - center.detach().unsqueeze(1)
            )
            out["probe_grid"] = p_fields

        return out


# ==============================================================================
# FAIR 2D BASELINES (EQUAL-INFORMATION FULL-PRIOR CONTROLS)
# ==============================================================================


class FNO2DPriorResidualBaseline(nn.Module):
    """Fair 3-layer 2D FNO Prior-Residual baseline with optional FineGrid native spectral readout."""

    def __init__(self, static_dim: int, phys_ch: int = 4, out_ch: int = 1, d: int = 48,
                 grid_size: int = 32, u_scale: float = 1.0, u_shift: float = 1.0, fine_grid: bool = False):
        super().__init__()
        self.d = d
        self.out_ch = out_ch
        self.u_scale = float(u_scale)
        self.u_shift = float(u_shift)
        self.fine_grid = bool(fine_grid)
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        self.lift = nn.Conv2d(d + 2 + phys_ch + out_ch, d, kernel_size=1)
        modes = min(8, grid_size // 2)
        self.blocks = nn.Sequential(*(DepthFNO2DBlock(d, modes_x=modes, modes_y=modes, local_laplacian=False) for _ in range(3)))
        self.proj = nn.Conv2d(d, out_ch, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @torch.no_grad()
    def fit_support_and_stats(self, static_train, support_train, beta=None):
        self.static_enc.fit_stats(static_train)
        return {}

    def _decode(self, s_ctx, u0, phys):
        B, _, H, W = u0.shape
        dev, dt = u0.device, u0.dtype
        prior = phys[:, : self.out_ch]
        gx = torch.linspace(0.0, 1.0, W, device=dev, dtype=dt).view(1, 1, 1, W).expand(B, 1, H, W)
        gy = torch.linspace(0.0, 1.0, H, device=dev, dtype=dt).view(1, 1, H, 1).expand(B, 1, H, W)
        phys_n = torch.cat([(prior - self.u_shift) / self.u_scale, phys[:, self.out_ch :]], dim=1)
        u0_n = (u0 - self.u_shift) / self.u_scale
        inp = torch.cat([s_ctx.view(B, self.d, 1, 1).expand(-1, -1, H, W), gx, gy, phys_n, u0_n], dim=1)
        delta = self.proj(self.blocks(self.lift(inp))) * self.u_scale
        return prior + delta

    def forward(self, u0_grid, phys_grid, static_inv, support_vec=None, query_shape=None, coarse_interp_only=False):
        s_ctx = self.static_enc(static_inv)
        u_grid = self._decode(s_ctx, u0_grid, phys_grid)
        u_query = u_grid
        if query_shape is not None and tuple(query_shape) != tuple(u0_grid.shape[-2:]):
            Hq, Wq = int(query_shape[0]), int(query_shape[1])
            if self.fine_grid:
                u0_hi = F.interpolate(u0_grid, size=(Hq, Wq), mode="bilinear", align_corners=True)
                p_hi = F.interpolate(phys_grid, size=(Hq, Wq), mode="bilinear", align_corners=True)
                u_query = self._decode(s_ctx, u0_hi, p_hi)
            else:
                u_query = F.interpolate(u_grid, size=(Hq, Wq), mode="bilinear", align_corners=True)
        return dict(u_grid=u_grid, u_query=u_query)


class APHYNITY2DFullPriorBaseline(FNO2DPriorResidualBaseline):
    """2D APHYNITY-FullPrior baseline: 2D spectral residual + minimal-norm L2 penalty."""

    def forward(self, u0_grid, phys_grid, static_inv, support_vec=None, query_shape=None, coarse_interp_only=False):
        out = super().forward(u0_grid, phys_grid, static_inv, support_vec, query_shape, coarse_interp_only)
        out["aug_delta"] = out["u_grid"] - phys_grid[:, : self.out_ch]
        out["u_scale_val"] = self.u_scale
        return out


class DeepONet2DPriorResidualBaseline(nn.Module):
    """Fair 2D DeepONet Prior-Residual baseline with continuous 2D Fourier coordinate trunk."""

    def __init__(self, static_dim: int, phys_ch: int = 4, out_ch: int = 1, d: int = 64,
                 u_scale: float = 1.0, u_shift: float = 1.0):
        super().__init__()
        self.d = d
        self.out_ch = out_ch
        self.u_scale = float(u_scale)
        self.u_shift = float(u_shift)
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        self.branch_enc = _SpatialSummaryEncoder(phys_ch + out_ch, d)
        self.branch_proj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d * out_ch))
        # 2D Fourier trunk: [x, y, sin/cos(pi*x, 2pi*x, pi*y, 2pi*y)] -> 10 dims
        self.trunk = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.bias = nn.Parameter(torch.zeros(1, out_ch, 1, 1))

    @torch.no_grad()
    def fit_support_and_stats(self, static_train, support_train, beta=None):
        self.static_enc.fit_stats(static_train)
        return {}

    def _eval_trunk(self, branch, H, W, dev, dt):
        B = branch.shape[0]
        gx = torch.linspace(0.0, 1.0, W, device=dev, dtype=dt).view(1, W).expand(H, W)
        gy = torch.linspace(0.0, 1.0, H, device=dev, dtype=dt).view(H, 1).expand(H, W)
        tf = torch.stack(
            [
                gx, gy,
                (math.pi * gx).sin(), (math.pi * gx).cos(),
                (2 * math.pi * gx).sin(), (2 * math.pi * gx).cos(),
                (math.pi * gy).sin(), (math.pi * gy).cos(),
                (2 * math.pi * gy).sin(), (2 * math.pi * gy).cos(),
            ],
            dim=-1,
        )  # (H, W, 10)
        tr = self.trunk(tf)  # (H, W, d)
        br = branch.view(B, self.out_ch, self.d)
        return torch.einsum("bcd,xyd->bcxy", br, tr) / math.sqrt(self.d) * self.u_scale + self.bias

    def forward(self, u0_grid, phys_grid, static_inv, support_vec=None, query_shape=None, coarse_interp_only=False):
        B, _, H, W = u0_grid.shape
        prior = phys_grid[:, : self.out_ch]
        phys_n = torch.cat([(prior - self.u_shift) / self.u_scale, phys_grid[:, self.out_ch :]], dim=1)
        u0_n = (u0_grid - self.u_shift) / self.u_scale
        b_vec = self.branch_proj(torch.cat([self.branch_enc(torch.cat([phys_n, u0_n], dim=1)), self.static_enc(static_inv)], dim=-1))
        u_grid = prior + self._eval_trunk(b_vec, H, W, u0_grid.device, u0_grid.dtype)
        u_query = u_grid
        if query_shape is not None and tuple(query_shape) != (H, W):
            Hq, Wq = int(query_shape[0]), int(query_shape[1])
            p_hi = F.interpolate(prior, size=(Hq, Wq), mode="bilinear", align_corners=True)
            u_query = p_hi + self._eval_trunk(b_vec, Hq, Wq, u0_grid.device, u0_grid.dtype)
        return dict(u_grid=u_grid, u_query=u_query)


class Transolver2DPriorResidualBaseline(nn.Module):
    """Equal-Prior 2D Transolver Baseline (Physics-Attention Neural Operator, Wu et al., ICML 2024).
    Linear-complexity O(H*W*G) slice-attention over 2D mesh tokens, supporting native zero-shot
    fine-grid evaluation (32x32 -> 128x128) on identical full-prior inputs.
    """

    def __init__(self, static_dim: int, phys_ch: int = 4, out_ch: int = 1, d: int = 48,
                 grid_size: int = 32, u_scale: float = 1.0, u_shift: float = 1.0, n_slices: int = 32):
        super().__init__()
        self.d = d
        self.out_ch = out_ch
        self.u_scale = float(u_scale)
        self.u_shift = float(u_shift)
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        self.lift = nn.Linear(d + 2 + phys_ch + out_ch, d)
        self.blocks = nn.ModuleList([PhysicsAttention1DBlock(d, n_slices=n_slices, n_heads=4, dropout=0.05) for _ in range(3)])
        self.proj = nn.Linear(d, out_ch)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @torch.no_grad()
    def fit_support_and_stats(self, static_train: torch.Tensor, support_train: torch.Tensor = None, beta=None) -> dict:
        self.static_enc.fit_stats(static_train)
        return {}

    def _decode(self, s_ctx: torch.Tensor, prior: torch.Tensor, phys_n: torch.Tensor, u0_n: torch.Tensor) -> torch.Tensor:
        B, _, H, W = prior.shape
        gx = torch.linspace(0.0, 1.0, W, device=prior.device, dtype=prior.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        gy = torch.linspace(0.0, 1.0, H, device=prior.device, dtype=prior.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        s_map = s_ctx.view(B, self.d, 1, 1).expand(-1, -1, H, W)
        x = torch.cat([s_map, gx, gy, phys_n, u0_n], dim=1).permute(0, 2, 3, 1).reshape(B, H * W, -1)
        x = self.lift(x)
        for blk in self.blocks:
            x = blk(x)
        delta = self.proj(x).reshape(B, H, W, self.out_ch).permute(0, 3, 1, 2) * self.u_scale
        return prior + delta

    def forward(self, u0_grid, phys_grid, static_inv, support_vec=None, query_shape=None, coarse_interp_only=False):
        B, _, H, W = u0_grid.shape
        s_ctx = self.static_enc(static_inv)
        prior = phys_grid[:, : self.out_ch]
        phys_n = torch.cat([(prior - self.u_shift) / self.u_scale, phys_grid[:, self.out_ch :]], dim=1)
        u0_n = (u0_grid - self.u_shift) / self.u_scale
        u_grid = self._decode(s_ctx, prior, phys_n, u0_n)
        u_query = u_grid
        if query_shape is not None and tuple(query_shape) != (H, W):
            Hq, Wq = int(query_shape[0]), int(query_shape[1])
            p_hi = F.interpolate(prior, size=(Hq, Wq), mode="bilinear", align_corners=True)
            pn_hi = F.interpolate(phys_n, size=(Hq, Wq), mode="bilinear", align_corners=True)
            u0_hi = F.interpolate(u0_n, size=(Hq, Wq), mode="bilinear", align_corners=True)
            u_query = self._decode(s_ctx, p_hi, pn_hi, u0_hi)
        return dict(u_grid=u_grid, u_query=u_query)


def compute_coreno_2d_loss(
    out: Dict[str, torch.Tensor],
    y_target: torch.Tensor,
    *,
    huber_beta: float = 0.1,
    w_grad: float = 0.10,
    lambda_act: float = LAMBDA_ACT,
    lambda_aphynity: float = 0.01,
) -> torch.Tensor:
    """Unified 2D loss shared across CoReNO2D and all 2D baselines."""
    pred = out["u_grid"]
    y = y_target.to(pred.dtype)
    l_field = F.smooth_l1_loss(pred, y, beta=huber_beta)

    # 2D Sobolev H^1 spatial gradient loss (shared identically across all models)
    if w_grad > 0.0:
        gx_p, gy_p = pred.diff(dim=-1), pred.diff(dim=-2)
        gx_y, gy_y = y.diff(dim=-1), y.diff(dim=-2)
        l_grad = 0.5 * (
            F.smooth_l1_loss(gx_p, gx_y, beta=huber_beta) + F.smooth_l1_loss(gy_p, gy_y, beta=huber_beta)
        )
        l_field = l_field + w_grad * l_grad

    # Zero-bias 2D tangential-normal gauge loss for CoReNO2D
    if "gauge_ortho" in out and out.get("use_action_loss", True) and lambda_act > 0.0:
        tr_mse = out.get("train_residual_mse", pred.new_tensor(1.0)).to(pred.dtype)
        sigma_r = tr_mse.clamp_min(1e-10).sqrt()
        loss_scale = torch.minimum(sigma_r, tr_mse / (2.0 * huber_beta)).clamp(1e-4, 2.0)
        l_field = l_field + lambda_act * loss_scale * (0.5 * out["gauge_ortho"] + out["gauge_warp"]).mean()

    # APHYNITY-2D minimal-norm residual penalty
    if "aug_delta" in out:
        us = float(out.get("u_scale_val", 1.0))
        l_field = l_field + lambda_aphynity * (out["aug_delta"] / us).square().mean()

    # Bagged 2D Epinet probe supervision
    if "probe_grid" in out:
        pg = out["probe_grid"]  # (B, 4, C, H, W)
        bag = torch.empty((pg.shape[0], pg.shape[1], 1, 1, 1), device=pg.device, dtype=pg.dtype).exponential_()
        errs = F.smooth_l1_loss(pg, y.unsqueeze(1).expand_as(pg), beta=huber_beta, reduction="none")
        l_field = l_field + 0.12 * (bag * errs).mean() / bag.mean().clamp_min(1e-6)

    return l_field


def make_model_2d(name: str, **kwargs) -> nn.Module:
    """Factory creating CoReNO2D, surgical 2D ablations, and fair 2D full-prior baselines."""
    switches = {
        "CoReNO2D": {},
        "Abl2D_StaticDistGate": {"static_gate": True},
        "Abl2D_FixedLambda1": {"fixed_lambda_one": True},
        "Abl2D_wo_Action": {"use_action_loss": False},
        "Abl2D_wo_Warp": {"use_warp": False},
        "Abl2D_wo_OrthoProj": {"use_ortho_proj": False},
    }
    if name in switches:
        return CoReNO2D(**kwargs, **switches[name])
    base_kw = {
        k: kwargs[k]
        for k in ("static_dim", "phys_ch", "out_ch", "d", "grid_size", "u_scale", "u_shift")
        if k in kwargs
    }
    if name == "FNO2D_PriorResidual":
        return FNO2DPriorResidualBaseline(**base_kw, fine_grid=False)
    if name == "FNO2D_PriorResidual_FineGrid":
        return FNO2DPriorResidualBaseline(**base_kw, fine_grid=True)
    if name == "APHYNITY2D_FullPrior":
        return APHYNITY2DFullPriorBaseline(**base_kw, fine_grid=False)
    if name == "Transolver2D_PriorResidual":
        return Transolver2DPriorResidualBaseline(**base_kw)
    if name == "DeepONet2D_PriorResidual":
        d_kw = {k: base_kw[k] for k in ("static_dim", "phys_ch", "out_ch", "u_scale", "u_shift") if k in base_kw}
        d_kw["d"] = int(round(kwargs.get("d", 48) * 1.5 / 8) * 8)
        return DeepONet2DPriorResidualBaseline(**d_kw)
    raise ValueError(f"Unknown 2D model: {name}")
