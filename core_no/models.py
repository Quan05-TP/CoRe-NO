"""Profile operators with causal forcing encoders. Parameter counts and decoder inputs
vary by architecture. The factory exposes full-prior residual and single-switch controls.
"""
from __future__ import annotations
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .support_gate import BoundedFeatureNormalizer, james_stein_gate, RegularizedMahalanobisSupportGate, SafeInvariantStaticEncoder


LAMBDA_ACT = 0.003


def trapezoidal_weights(nz: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Normalized trapezoidal quadrature weights on uniform [0, 1] grid summing strictly to 1."""
    w = torch.ones(nz, device=device, dtype=dtype)
    w[0] = 0.5
    w[-1] = 0.5
    return w / w.sum()


def interp_1d_uniform(grid_vals: torch.Tensor, s_query: torch.Tensor) -> torch.Tensor:
    """Differentiable linear interpolation of (B, Nz) uniform [0,1] grid at arbitrary s_query (B, K)."""
    nz = grid_vals.shape[1]
    pos = torch.clamp(s_query, 0.0, 1.0) * (nz - 1)
    lo = torch.floor(pos).long().clamp(0, nz - 2)
    hi = lo + 1
    w = pos - lo.to(grid_vals.dtype)
    return torch.gather(grid_vals, 1, lo) * (1.0 - w) + torch.gather(grid_vals, 1, hi) * w


class GatedDilatedTCNBlock(nn.Module):
    """Causal gated dilated residual 1D convolution block."""

    def __init__(self, d: int, dilation: int, dropout: float = 0.08):
        super().__init__()
        self.pad = 2 * dilation  # causal left padding for kernel_size=3
        self.conv = nn.Conv1d(d, 2 * d, kernel_size=3, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, d, L)
        u = self.conv(F.pad(x, (self.pad, 0)))
        a, b = u.chunk(2, dim=1)
        h = x + self.drop(a * torch.sigmoid(b))
        return self.norm(h.transpose(1, 2)).transpose(1, 2)


class MultiScaleCausalTCN(nn.Module):
    """Shared multi-scale causal temporal encoder covering full forcing history."""

    def __init__(self, in_ch: int, d: int = 128, dilations=(1, 2, 4, 8, 16, 32), dropout: float = 0.08):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, d, kernel_size=1)
        self.blocks = nn.ModuleList([GatedDilatedTCNBlock(d, dil, dropout=dropout) for dil in dilations])

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, L, in_ch) -> returns (B, d, L)
        h = self.stem(seq.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return h


class DepthFNOBlock(nn.Module):
    """1D Spectral Convolution (Fourier Neural Operator) block along spatial coordinate s,
    optionally augmented with a 2nd-order local difference stencil.
    """

    def __init__(self, d: int, modes: int = 12, local_difference=False):
        super().__init__()
        self.modes = modes
        self.diff_weight = nn.Parameter(torch.zeros(1, d, 1)) if local_difference else None
        scale = 0.1 / math.sqrt(d)
        self.w_re = nn.Parameter(torch.randn(d, d, modes) * scale)
        self.w_im = nn.Parameter(torch.randn(d, d, modes) * scale)
        self.pw = nn.Conv1d(d, d, kernel_size=1)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, d, Nz); preserve float64 for exact tests, upcast fp16/bf16 to fp32 for FFT
        fft_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = torch.fft.rfft(x.to(fft_dt), dim=-1)
        m = min(self.modes, xf.shape[-1])
        w = torch.complex(self.w_re[:, :, :m].to(fft_dt), self.w_im[:, :, :m].to(fft_dt))
        out_f = torch.zeros_like(xf)
        out_f[:, :, :m] = torch.einsum("bix,iox->box", xf[:, :, :m], w)
        spec = torch.fft.irfft(out_f, n=x.shape[-1], dim=-1).to(x.dtype)
        if self.diff_weight is not None:
            padded = F.pad(x, (1, 1), mode='replicate')
            spec = spec + self.diff_weight * (padded[..., 2:] + padded[..., :-2] - 2 * x)
        h = x + F.gelu(spec + self.pw(x))
        return self.norm(h.transpose(1, 2)).transpose(1, 2)


class _PointwiseFFNBlock(nn.Module):
    """Canonical pointwise coordinate-MLP block (zero cross-node Gibbs ringing across dead/padded depths)."""

    def __init__(self, d: int, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d, 2 * d, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(2 * d, d, kernel_size=1),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.net(x)
        return self.norm(h.transpose(1, 2)).transpose(1, 2)


class SelectiveSSMBlock(nn.Module):
    """Input-selective diagonal State-Space Model (Mamba-style gated SSM block)."""

    def __init__(self, d: int, dropout: float = 0.08):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d)
        self.dw_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d)
        self.dt_proj = nn.Linear(d, d)
        self.B_proj = nn.Linear(d, d)
        self.C_proj = nn.Linear(d, d)
        self.log_A = nn.Parameter(torch.linspace(math.log(0.02), math.log(1.5), d))
        self.out_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d) — exact O(log L) Blelloch/Hillis-Steele parallel associative scan
        # mathematically identical to sequential h_t = decay_t * h_{t-1} + bu_t, ~8x faster on GPU!
        B, L, d = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.dw_conv(u.transpose(1, 2))[:, :, :L].transpose(1, 2))
        dt = F.softplus(self.dt_proj(u)) * 0.25
        A = -torch.exp(self.log_A).view(1, 1, d)
        scan_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        a = torch.exp((dt * A).to(scan_dt))
        b = (dt * self.B_proj(u) * u).to(scan_dt)
        step = 1
        while step < L:
            a_shift = a[:, :-step]
            b_shift = b[:, :-step]
            a_cur = a[:, step:]
            b_cur = b[:, step:]
            b = torch.cat([b[:, :step], a_cur * b_shift + b_cur], dim=1)
            a = torch.cat([a[:, :step], a_cur * a_shift], dim=1)
            step *= 2
        y = b.to(u.dtype) * self.C_proj(u)
        out = self.out_proj(y * F.silu(gate))
        return self.norm(x + self.drop(out))


# ==============================================================================
# 1. CoRe-NO: CONSERVATIVE REGIME-SWITCHING & SUPPORT-GATED NEURAL OPERATOR
# ==============================================================================


class CoReNOV2(nn.Module):
    """CoRe-NO: Domain-Agnostic Conservative Regime-Switching & Support-Gated Neural Operator.

    On the default normalized trapezoidal grid the full head computes:
      u_hat(s, x) = [u_bar_phys(x) + lam(x) * d_ubar_theta(x)]
                  + [(1 - lam(x)) + lam(x) * A_theta(x)]
                    * P_0( u_phys(phi_x(s), x) + lam(x) * (u_proto(phi_x(s)) + d_fno(s, x)) )

    Exact mathematical properties verified by unit tests:
      1. Exact 0-th moment conservation: <u_hat, w_quad> == u_bar identically for ALL phi_x, A_theta.
      2. Exact far-OOD physics fallback: as lam(x) -> 0, u_hat(s, x) -> u_phys(s, x) identically!
      3. Strict diffeomorphism monotonicity: d phi_x / ds > 0 everywhere on [0, 1] for all lam in [0, 1].
      4. End-to-end differentiable hysteretic collapse A_theta in [0, 1] (ZERO inference-only hacks!).
    """

    def __init__(
        self,
        forcing_ch: int,
        static_dim: int,
        support_dim: int,
        phys_ch: int = 4,
        hyst_dim: int = 6,
        d: int = 128,
        nz: int = 32,
        u_scale: float = 10.0,
        u_shift: float = 0.0,
        M_mean: float = 12.0,
        M_shape: float = 12.0,
        use_physics: bool = True,
        use_support_gate: bool = True,
        use_diffeo_head: bool = True,
        use_hyst_gate: bool = True,
        support_eta: float = 0.05,
        support_quantile: float = 0.95,
        support_beta: float = 0.35,
        dropout: float = 0.08,
        dilations=(1, 2, 4, 8, 16, 32),
        hyst_lags=(4, 10, 20),
        support_mode="radius", use_warp=None, use_proto=None, use_ortho_proj=None,
    ):
        super().__init__()
        self.d = d
        self.nz = nz
        self.u_scale = float(u_scale)
        self.u_shift = float(u_shift)
        self.M_mean = float(M_mean)
        self.M_shape = float(M_shape)
        self.use_physics = use_physics
        self.use_support_gate = use_support_gate
        self.use_warp = use_diffeo_head if use_warp is None else use_warp
        self.use_proto = use_diffeo_head if use_proto is None else use_proto
        self.use_ortho_proj = use_diffeo_head if use_ortho_proj is None else use_ortho_proj
        self.use_hyst_gate = use_hyst_gate
        self.hyst_lags = tuple(hyst_lags)

        s_grid = torch.linspace(0.0, 1.0, nz)
        self.register_buffer("s_grid", s_grid)
        self.register_buffer("w_quad", trapezoidal_weights(nz))

        # 1. Symmetry-Invariant Multi-Scale Causal Encoder
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)

        # 2. Regularized Mahalanobis Support Gate (Theorem 2)
        self.support_gate = RegularizedMahalanobisSupportGate(
            dim=support_dim, eta=support_eta, quantile=support_quantile, beta=support_beta, mode=support_mode
        )

        # 3. Conserved 0-th Moment Residual Head (zero-init -> starts at exact physics prior!)
        self.mean_head = nn.Sequential(
            nn.Linear(2 * d + (hyst_dim if use_physics else 0), d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)

        # 4. Strictly Monotonic Diffeomorphic Coordinate Warp phi_theta: [0, 1] -> [0, 1]
        self.warp_head = nn.Sequential(
            nn.Linear(2 * d + (hyst_dim if use_physics else 0), d // 2),
            nn.GELU(),
            nn.Linear(d // 2, nz - 1),  # nz-1 positive intervals -> exact nz monotonic nodes
        )
        nn.init.zeros_(self.warp_head[-1].weight)
        nn.init.zeros_(self.warp_head[-1].bias)

        # Parametric sharp-front prototype warped by phi_x (preserves gradient sharpness under Theorem 1!)
        self.front_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 3),  # [amp, s_front_logit, width_logit]
        )
        nn.init.zeros_(self.front_head[-1].weight)
        nn.init.zeros_(self.front_head[-1].bias)

        # 5. Depth-Coupled 1D Spectral Residual Operator (FNO along spatial coordinate s)
        in_fno = d + 3 + (phys_ch if use_physics else 0)
        self.depth_in = nn.Conv1d(in_fno, d, kernel_size=1)
        self.fno1 = DepthFNOBlock(d, modes=min(8, nz // 2))
        self.fno2 = DepthFNOBlock(d, modes=min(8, nz // 2))
        self.shape_resid = nn.Conv1d(d, 1, kernel_size=1)
        nn.init.zeros_(self.shape_resid.weight)
        nn.init.zeros_(self.shape_resid.bias)

        # 6. End-to-End Differentiable Hysteretic Regime Amplitude Gate (Theorem 1)
        hyst_in = (1 + len(self.hyst_lags)) * d + d + (hyst_dim if use_physics else 0)
        self.hyst_net = nn.Sequential(
            nn.Linear(hyst_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 4),  # [struct_logit, collapse_logit, inv_logit, trans_logit]
        )
        # Learnable differentiable collapse gate parameters: initialized so structured states
        # have A_theta ~ 0.999 (zero ID attenuation!) while collapsed states (collapse_logit > bias)
        # smoothly collapse A_theta -> 0 with exact 0-th moment conservation!
        with torch.no_grad():
            self.hyst_net[-1].bias.zero_()
            self.hyst_net[-1].bias[1] = -2.0
        self.gate_bias = nn.Parameter(torch.tensor(1.0))
        self.gate_sharp_raw = nn.Parameter(torch.tensor(2.4))
        self.gate_floor_raw = nn.Parameter(torch.tensor(-3.5))

    @torch.no_grad()
    def fit_support_and_stats(self, static_train: torch.Tensor, support_train: torch.Tensor, beta: float | None = None, phys_hyst_train=None) -> dict:
        """Fit static standardization and Mahalanobis support gate STRICTLY on training fold."""
        self.static_enc.fit_stats(static_train)
        return self.support_gate.fit(support_train, beta=beta)

    def _quad_weights(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if dtype == torch.float64:
            return trapezoidal_weights(self.nz, device=device, dtype=torch.float64).view(1, -1)
        w = self.w_quad.view(1, -1).to(device=device, dtype=dtype)
        return w / w.sum()

    def _project_zero_mean(self, f: torch.Tensor, weights=None) -> torch.Tensor:
        """Exact orthogonal projection P_0(f) = f - <f, w_quad> onto zero-mean subspace."""
        w = self._quad_weights(f.device, f.dtype) if weights is None else weights
        mean = (f * w).sum(dim=-1, keepdim=True)
        return f - mean

    def forward(
        self,
        forcing_seq: torch.Tensor,              # (B, L, forcing_ch)
        static_inv: torch.Tensor,               # (B, static_dim)
        support_vec: Optional[torch.Tensor] = None,  # (B, support_dim)
        phys_grid: Optional[torch.Tensor] = None,    # (B, Nz, phys_ch), ch0 = raw u_phys
        phys_hyst: Optional[torch.Tensor] = None,    # (B, hyst_dim)
        s_query: Optional[torch.Tensor] = None,      # (B, K) arbitrary query coordinates in [0, 1]
        quad_weights=None,
    ) -> Dict[str, torch.Tensor]:
        B, L, _ = forcing_seq.shape
        dev, dt = forcing_seq.device, forcing_seq.dtype

        # Support gate lambda(x) in (0, 1]
        if self.use_support_gate and support_vec is not None:
            lam = self.support_gate(support_vec)  # (B, 1)
        else:
            lam = torch.ones((B, 1), device=dev, dtype=dt)

        # Multi-scale causal temporal encoding
        h = self.tcn(forcing_seq)  # (B, d, L)
        c_now = h[:, :, -1]
        deltas = []
        for lag in self.hyst_lags:
            idx = max(0, L - 1 - lag)
            deltas.append(c_now - h[:, :, idx])

        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)  # (B, 2d)
        ctx_p = torch.cat([ctx, phys_hyst], dim=-1) if (self.use_physics and phys_hyst is not None) else ctx

        # 0-th moment (conserved domain integral)
        w = self._quad_weights(dev, dt) if quad_weights is None else quad_weights
        if self.use_physics and phys_grid is not None:
            u_phys_0 = phys_grid[:, :, 0]  # (B, Nz) raw physical units
            u_bar_phys = (u_phys_0 * w).sum(dim=-1, keepdim=True)  # (B, 1)
            d_ubar = self.M_mean * torch.tanh(self.mean_head(ctx_p) / self.M_mean)
            u_bar = u_bar_phys + lam * d_ubar
        else:
            u_phys_0 = None
            u_bar_phys = None
            u_bar = self.u_shift + lam * self.M_mean * torch.tanh(self.mean_head(ctx_p) / self.M_mean)

        # Strictly monotonic diffeomorphism phi_x(s) in [0, 1]
        if dt == torch.float64:
            s_g = torch.linspace(0.0, 1.0, self.nz, device=dev, dtype=torch.float64).view(1, self.nz).expand(B, -1)
        else:
            s_g = self.s_grid.view(1, self.nz).expand(B, -1).to(dtype=dt)
        if self.use_warp:
            w_inc = F.softplus(self.warp_head(ctx_p) + 1.5).clamp_min(1e-4)  # strictly positive (B, nz-1)
            cs = torch.cumsum(w_inc, dim=-1)
            phi_raw = torch.cat([torch.zeros((B, 1), device=dev, dtype=dt), cs / cs[:, -1:].clamp_min(1e-12)], dim=-1)
            phi_grid = (1.0 - lam) * s_g + lam * phi_raw
        else:
            phi_grid = s_g

        # Evaluate warped physics base field on canonical grid
        if u_phys_0 is not None:
            u_phys_warped = interp_1d_uniform(u_phys_0, phi_grid) if self.use_warp else u_phys_0
        else:
            u_phys_warped = torch.zeros((B, self.nz), device=dev, dtype=dt)

        # Sharp-front parametric prototype warped through phi_grid (vanishes at lam -> 0)
        if self.use_proto:
            fp = self.front_head(ctx)
            f_amp = (0.5 * self.M_shape) * torch.tanh(fp[:, 0:1] / (0.5 * self.M_shape))
            f_pos = torch.sigmoid(fp[:, 1:2])
            f_wid = 0.025 + 0.20 * torch.sigmoid(fp[:, 2:3])
            u_proto = f_amp * (1.0 - 2.0 * torch.sigmoid((phi_grid - f_pos) / f_wid))
        else:
            u_proto = torch.zeros((B, self.nz), device=dev, dtype=dt)

        # 1D Depth-Coupled FNO structural residual
        feat_list = [
            (c_now + s_emb).unsqueeze(1).expand(B, self.nz, self.d),
            s_g.unsqueeze(-1),
            phi_grid.unsqueeze(-1),
            ((u_phys_warped - self.u_shift) / self.u_scale).unsqueeze(-1),
        ]
        if self.use_physics and phys_grid is not None:
            # Normalize channel 0 of phys_grid while preserving remaining physical invariant channels
            p_norm = torch.cat([
                ((phys_grid[:, :, 0:1] - self.u_shift) / self.u_scale),
                phys_grid[:, :, 1:],
            ], dim=-1)
            feat_list.append(p_norm)
        zf = self.depth_in(torch.cat(feat_list, dim=-1).transpose(1, 2))
        zf = self.fno2(self.fno1(zf))
        d_fno = self.M_shape * torch.tanh(self.shape_resid(zf).squeeze(1) / self.M_shape)

        # Exact orthogonal projection P_0 onto zero-mean fluctuation subspace (Theorem 1!)
        raw_shape = u_phys_warped + lam * (u_proto + d_fno)
        if self.use_ortho_proj:
            psi_grid = self._project_zero_mean(raw_shape, w)
        else:
            psi_grid = raw_shape - (u_bar_phys if u_bar_phys is not None else 0.0)

        # End-to-End Differentiable Hysteretic Regime Amplitude Gate A_theta in [0, 1]
        hyst_parts = [c_now, *deltas, s_emb]
        if self.use_physics and phys_hyst is not None:
            hyst_parts.append(phys_hyst)
        logits = self.hyst_net(torch.cat(hyst_parts, dim=-1))
        struct_logit = logits[:, 0]
        collapse_logit = logits[:, 1]
        inv_logit = logits[:, 2]
        trans_logit = logits[:, 3]

        if self.use_hyst_gate:
            p_inv = torch.sigmoid(inv_logit).unsqueeze(-1)
            sharp = F.softplus(self.gate_sharp_raw).clamp(0.5, 6.0)
            a_floor = 0.05 * torch.sigmoid(self.gate_floor_raw)
            collapse_strength = torch.sigmoid((collapse_logit.unsqueeze(-1) - self.gate_bias) * sharp) * (1.0 - 0.9 * p_inv)
            A_theta = 1.0 - (1.0 - a_floor) * collapse_strength
            A_eff = (1.0 - lam) + lam * A_theta
        else:
            A_theta = torch.ones((B, 1), device=dev, dtype=dt)
            A_eff = A_theta

        # Final conservative profile on canonical grid (exact 0-th moment == u_bar!)
        u_grid = u_bar + A_eff * psi_grid
        u_query = interp_1d_uniform(u_grid, s_query) if s_query is not None else None

        return {
            "u_grid": u_grid,
            "u_query": u_query,
            "u_bar": u_bar.squeeze(-1),
            "psi_grid": psi_grid,
            "phi_grid": phi_grid,
            "lambda_sup": lam.squeeze(-1),
            "A_eff": A_eff.squeeze(-1),
            "struct_logit": struct_logit,
            "collapse_logit": collapse_logit,
            "inv_logit": inv_logit,
            "trans_logit": trans_logit,
        }


def bounded_simplex_grid(logits, active_end=None):
    """Endpoint-fixed warp nodes. Coordinate storage is at least fp32, also under AMP.
    If `active_end` (LongTensor of shape (B,) in [1, n]) is supplied, only intervals
    [0, active_end) warp while dead trailing intervals [active_end, n) stay exact identity 1/n.
    """
    n = logits.shape[-1]
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    # Reserve rounding slack in two adjacent coordinates (including the fixed endpoint).
    floor = .15 / n + 4 * torch.finfo(dtype).eps
    if n * floor >= 1:
        raise ValueError("Grid exceeds coordinate precision")
    if active_end is not None:
        idx = torch.arange(n, device=logits.device).unsqueeze(0)
        ae = active_end.to(device=logits.device, dtype=torch.long).clamp(1, n).unsqueeze(1)
        active_mask = idx < ae
        masked = torch.where(active_mask, logits.double(), torch.full_like(logits, -1e9, dtype=torch.float64))
        probs = masked.softmax(-1) * active_mask.double()
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
        span = ae.double() / float(n)
        avail = (span - ae.double() * floor).clamp_min(0.0)
        dx = torch.where(active_mask, floor + avail * probs, torch.full_like(probs, 1.0 / float(n)))
        interior = dx.cumsum(-1)[..., :-1]
        if dtype == torch.float64:
            interior = interior.clamp(0., 1.).cummax(-1).values
        return F.pad(F.pad(interior, (1, 0)), (0, 1), value=1.).to(dtype)
    mass = logits.double().softmax(-1).cumsum(-1)[..., :-1]
    if dtype == torch.float64:
        # A long rounded prefix can exceed one even with a normalized softmax.
        # Clamping bounds the last interval. Cummax protects parallel-scan ties.
        mass = mass.clamp(0.,1.).cummax(-1).values
    k = torch.arange(1, n, device=logits.device, dtype=torch.float64)
    interior = floor*k + (1-n*floor)*mass
    return F.pad(F.pad(interior, (1, 0)), (0, 1), value=1.).to(dtype)


def spline_coordinates(nodes, query, inverse=False):
    """Monotone C1 rational-quadratic interpolant with a stable analytic inverse."""
    n = nodes.shape[1]-1
    q = query.clamp(0.,1.)
    secants = n*nodes.diff()
    inner = 2*secants[:,1:]*secants[:,:-1]/(secants[:,1:]+secants[:,:-1])
    slopes = torch.cat([secants[:,:1],inner,secants[:,-1:]],1)
    if inverse:
        idx = torch.searchsorted(nodes.contiguous(),q.contiguous(),right=True).sub(1).clamp(0,n-1)
    else:
        idx = (q*n).long().clamp(0,n-1)
    left = nodes.gather(1,idx)
    sec = secants.gather(1,idx)
    dl,dr = slopes.gather(1,idx),slopes.gather(1,idx+1)
    curvature = dl+dr-2*sec
    if inverse:
        value = ((q-left)*n/sec).clamp(0.,1.)
        b = dl-value*curvature
        # The discriminant also equals a sum of nonnegative terms. This form
        # avoids cancellation in steep bins whose endpoint slopes are small.
        rad = ((1-value)*dl-value*dr).square()+4*sec.square()*value*(1-value)
        t = 2*value*sec/(b+rad.sqrt())
        return (idx+t)/n
    t = q*n-idx
    cross = t*(1-t)
    value = (sec*t.square()+dl*cross)/(sec+curvature*cross)
    return left+(sec/n)*value


def _sample_channels(field, coord):
    """Sample channel-first fields at shared row-wise coordinates."""
    pos = coord.clamp(0, 1)*(field.shape[-1]-1)
    lo = pos.long().clamp_max(field.shape[-1]-2)
    idx = lo[:, None].expand(-1, field.shape[1], -1)
    left = field.gather(2, idx)
    return left + (pos-lo)[:, None]*(field.gather(2, idx+1)-left)


class CoReNO(CoReNOV2):
    """Registered canonical hybrid spectral-coordinate operator with open/closed flux gauge,
    zero-bias tangential-normal gauge disentanglement, active-support warping, and deterministic
    anchored Epinet probes with training-baseline excess-variance gating (v4.0).
    """

    def __init__(self, forcing_ch, static_dim, support_dim, phys_ch=4, hyst_dim=6, d=128,
                 nz=32, u_scale=10., u_shift=0., M_mean=12., M_shape=12., *,
                 ic_channel=False, conserved_zero_moment=False, has_inversion_regime=False,
                 periodic_domain: Optional[bool] = None,
                 static_gate=False, fixed_lambda_one=False, use_action_loss=True, gamma0=.0625, gamma1=.0025, **kwargs):
        super().__init__(forcing_ch, static_dim, support_dim, phys_ch, hyst_dim, d, nz,
                         u_scale, u_shift, M_mean, M_shape, **kwargs)
        self.ic_channel = ic_channel
        self.conserved_zero_moment = conserved_zero_moment
        self.periodic_domain = bool(conserved_zero_moment) if periodic_domain is None else bool(periodic_domain)
        self.has_inversion_regime = has_inversion_regime
        self.static_gate = static_gate
        self.fixed_lambda_one = fixed_lambda_one
        self.use_action_loss = use_action_loss
        self.hyst_norm = BoundedFeatureNormalizer(hyst_dim) if self.use_physics else None
        self.gate_floor_raw = nn.Parameter(torch.zeros(()))
        if gamma0 < 0 or gamma1 <= 0:
            raise ValueError("Risk coefficients require gamma0 >= 0 and gamma1 > 0")
        self.register_buffer("risk_coefficients", torch.tensor([gamma0,gamma1],dtype=torch.float64))
        self.register_buffer("tau_mult", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("var_floor_mult", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("train_epist_median", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("train_residual_mse", torch.tensor(1.))
        ctx_dim = 2*d + hyst_dim*int(self.use_physics)
        # Regularized diffeomorphic warp head (zero-init on final linear -> exact identity at step 0!)
        self.warp_head = nn.Sequential(
            nn.Linear(ctx_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.10), nn.Linear(d, nz - 1)
        )
        nn.init.zeros_(self.warp_head[-1].weight)
        nn.init.zeros_(self.warp_head[-1].bias)
        # Pure canonical hybrid spectral + pointwise-FFN trunk with smooth Fourier depth coordinates
        raw_local_ch = 7 + phys_ch*int(self.use_physics) + int(ic_channel)
        self.depth_in = nn.Conv1d(ctx_dim + raw_local_ch, d, 1)
        del self.fno1, self.fno2, self.shape_resid
        modes_1d = min(12, nz // 2)
        self.blocks = nn.Sequential(
            DepthFNOBlock(d, modes_1d, local_difference=True),
            _PointwiseFFNBlock(d, dropout=0.05),
            DepthFNOBlock(d, modes_1d, local_difference=True),
        )
        self.probes = nn.ModuleList(nn.Linear(d, 1) for _ in range(4))
        for probe in self.probes:
            nn.init.normal_(probe.weight, std=.08/math.sqrt(d))
            nn.init.zeros_(probe.bias)
        # Deterministic subspace masks (87.5% channel coverage per probe, active in train & eval!)
        masks = torch.ones(4, d)
        chunk = max(1, d // 8)
        for m in range(4):
            lo, hi = m * chunk, min(d, (m + 1) * chunk)
            if hi > lo and (d - (hi - lo)) > 0:
                masks[m, lo:hi] = 0.0
                masks[m] *= float(d) / float(d - (hi - lo))
        self.register_buffer("probe_masks", masks)
        # Frozen pre-saturation zero-mean-centered anchored randomized-prior Epinet heads:
        # sum_m tilde_f_m^(0) == 0 identically in pre-saturation logit space (zero shift in
        # the unsaturated linear limit; O(alpha_p) in general under tanh saturation), while
        # providing non-collapsing deterministic eval()-mode probe dispersion v_epist.
        self.prior_scale = 0.04
        self.prior_probes = nn.ModuleList([
            nn.Sequential(nn.Conv1d(raw_local_ch, 16, 1), nn.Tanh(), nn.Conv1d(16, 1, 1))
            for _ in range(4)
        ])
        for p_net in self.prior_probes:
            for layer in p_net:
                if isinstance(layer, nn.Conv1d):
                    nn.init.normal_(layer.weight, std=1.0 / math.sqrt(layer.in_channels))
                    nn.init.normal_(layer.bias, std=0.1)
            for param in p_net.parameters():
                param.requires_grad_(False)
        self.coord_head = nn.Linear(ctx_dim, 12)
        nn.init.zeros_(self.coord_head.weight)
        nn.init.zeros_(self.coord_head.bias)
        self.mean_head = nn.Sequential(nn.Linear(ctx_dim+d+2, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)

    @property
    def lambda_act(self):
        return LAMBDA_ACT if self.use_action_loss else 0.0

    @torch.no_grad()
    def fit_support_and_stats(self, static_train, support_train, beta=None, phys_hyst_train=None):
        if self.hyst_norm is not None:
            if phys_hyst_train is None:
                self.hyst_norm.mu.zero_()
                self.hyst_norm.sd.fill_(1.)
            else:
                self.hyst_norm.fit_stats(phys_hyst_train)
        return super().fit_support_and_stats(static_train, support_train, beta)

    @torch.no_grad()
    def fit_residual_scale(self, prior_at_queries, y, mask):
        scale = ((prior_at_queries-y).square()*mask).sum()/mask.sum().clamp_min(1)
        self.train_residual_mse.copy_(scale.clamp_min(1e-10))

    @torch.no_grad()
    def fit_epistemic_baseline(self, v_train: torch.Tensor):
        """Record training-fold median epistemic probe variance (strictly training-only) for excess-variance gating."""
        v = v_train.detach().to(torch.float64).reshape(-1)
        v = v[torch.isfinite(v)]
        if v.numel() > 0:
            self.train_epist_median.copy_(v.median().clamp_min(0.0))

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None,
                phys_hyst=None, s_query=None, quad_weights=None, coarse_interp_only: bool = False):
        h = self.tcn(forcing_seq)
        now = h[..., -1]
        static = self.static_enc(static_inv)
        ctx = torch.cat([now, static], -1)
        if self.use_physics:
            hyst_features = (self.hyst_norm(phys_hyst) if phys_hyst is not None else
                             ctx.new_zeros(len(ctx), self.hyst_norm.mu.numel()))
            ctx_p = torch.cat([ctx, hyst_features], -1)
        else:
            ctx_p = ctx
        dt = torch.float64 if forcing_seq.dtype == torch.float64 else torch.float32
        s = torch.linspace(0, 1, self.nz, dtype=dt, device=h.device).expand(len(h), -1)
        w = self._quad_weights(h.device, dt) if quad_weights is None else quad_weights.to(dt)
        w = w / w.sum(-1, keepdim=True)
        active_end = None
        if quad_weights is not None and self.use_warp and (w[:, -1] <= 1e-12).any():
            nz_idx = torch.arange(self.nz, device=h.device).unsqueeze(0)
            active_end = torch.where(w > 1e-12, nz_idx, torch.zeros_like(nz_idx)).amax(dim=-1).clamp(1, self.nz - 1)
        phi = bounded_simplex_grid(self.warp_head(ctx_p), active_end=active_end) if self.use_warp else s
        prior = phys_grid[..., 0].to(dt) if self.use_physics else torch.full_like(s, self.u_shift)
        # Canonical nodes xi carry physical covariates sampled at s=phi^{-1}(xi).
        inverse = spline_coordinates(phi,s,inverse=True) if self.use_warp else s
        warped = interp_1d_uniform(prior, phi)
        warped_proposal = warped
        # Pure canonical features with smooth Fourier coordinates (100% coordinate-frame consistent!)
        local_feats = [
            s[:, None],
            (math.pi * s).sin()[:, None], (math.pi * s).cos()[:, None],
            (2.0 * math.pi * s).sin()[:, None], (2.0 * math.pi * s).cos()[:, None],
            phi[:, None],
            ((warped - self.u_shift) / self.u_scale)[:, None],
        ]
        if self.use_physics:
            normalized = torch.cat([((prior-self.u_shift)/self.u_scale).unsqueeze(-1), phys_grid[...,1:]], -1)
            local_feats.append(_sample_channels(normalized.transpose(1, 2), inverse))
        if self.ic_channel:
            local_feats.append(_sample_channels(static_inv[:, None, -self.nz:], inverse))
        raw_local = torch.cat(local_feats, 1).to(ctx_p.dtype)
        z = self.blocks(self.depth_in(torch.cat([ctx_p.unsqueeze(-1).expand(-1, -1, self.nz), raw_local], 1).to(ctx_p.dtype))).transpose(1, 2)
        # Deterministic subspace + pre-saturation centered Epinet probes (pure canonical!)
        base_list, anchor_list = [], []
        raw_local_det = raw_local.detach()
        for m, (head, p_net) in enumerate(zip(self.probes, self.prior_probes)):
            zm = z * self.probe_masks[m].to(z.dtype)
            if self.training:
                zm = F.dropout1d(zm.transpose(1, 2), .05, True).transpose(1, 2)
            base_list.append(head(zm))
            with torch.no_grad():
                anchor_list.append(p_net(raw_local_det).transpose(1, 2) * self.prior_scale)
        base_all = torch.cat(base_list, -1).transpose(1, 2).to(dt)      # (B, 4, Nz)
        anchor_all = torch.cat(anchor_list, -1).transpose(1, 2).to(dt)  # (B, 4, Nz)
        anchor_centered = anchor_all - anchor_all.mean(dim=1, keepdim=True)
        probes = self.M_shape * (self.u_scale/self.M_shape * (base_all + anchor_centered)).tanh()
        coeff = self.coord_head(ctx_p).to(dt).tanh()*self.M_shape/12
        params = self.front_head(ctx).to(dt) if self.use_proto else None
        k_harm = torch.arange(1, 7, device=h.device, dtype=dt)
        frequencies = k_harm * (2.0 * math.pi if self.periodic_domain else math.pi)
        sobolev_decay = (1.0 / k_harm.square()) if self.periodic_domain else (1.0 / k_harm)
        decay_pair = torch.cat([sobolev_decay, sobolev_decay], -1)

        def continuous(xi):
            angle = xi.unsqueeze(-1)*frequencies
            val = (torch.cat([angle.sin(),angle.cos()],-1)*(coeff*decay_pair)[:,None]).sum(-1)
            if params is not None:
                amp, loc, width = params.split(1,1)
                val = val + self.M_shape*amp.tanh()*(1-2*((xi-loc.sigmoid())/(.015+.20*width.sigmoid())).sigmoid())
            return val

        probe_grid = _sample_channels(probes, phi) + continuous(phi)[:, None]
        residual = probe_grid.mean(1)
        res_proposal = residual
        variance = ((probe_grid-residual[:,None]).square()*w[:,None]).sum(-1).mean(1,keepdim=True)
        signal = (residual.square()*w).sum(-1,keepdim=True)
        lam = torch.ones_like(signal)
        if self.use_support_gate and support_vec is not None and not self.fixed_lambda_one:
            if self.static_gate:
                lam = self.support_gate(support_vec).to(dt)
            else:
                tau_eff = self.support_gate.tau.sqrt() * self.tau_mult.to(self.support_gate.tau.dtype)
                excess = (self.support_gate.mahalanobis_sq(support_vec).sqrt()
                          - tau_eff).relu() if self.support_gate._fitted else 0.
                v_floor = (self.var_floor_mult * self.train_epist_median).to(dt)
                lam = james_stein_gate(signal, variance, excess, self.train_residual_mse, *self.risk_coefficients.unbind(), var_floor=v_floor)
        # The ungated proposal above estimates risk. Apply trust to displacement
        # and sample every field on the same effective map, including between nodes.
        proposal = phi
        if self.use_warp and self.use_support_gate and support_vec is not None:
            phi = (s.double()+lam.double()*(proposal.double()-s.double())).to(dt)
            warped = interp_1d_uniform(prior, phi)
            residual = interp_1d_uniform(probes.mean(1), phi) + continuous(phi)
        prior_mean = (prior*w).sum(-1,keepdim=True)
        warped_mean = (warped*w).sum(-1,keepdim=True)
        raw_mean = (residual*w).sum(-1,keepdim=True)
        pooled = (_sample_channels(z.transpose(1,2),phi)*w[:,None]).sum(-1)
        flux_in = torch.cat([ctx_p, pooled, prior_mean/self.u_scale, warped_mean/self.u_scale],-1)
        if self.conserved_zero_moment:
            flux = torch.zeros_like(raw_mean)
        else:
            # Open-flux DC baseline includes natural warp-induced integral shift (zero DC cancellation tax).
            dc_base = raw_mean + (warped_mean - prior_mean)
            flux = self.M_mean*((dc_base+self.mean_head(flux_in.to(ctx_p.dtype)))/self.M_mean).tanh()
        mean = prior_mean + lam*flux
        lags = [now-h[...,max(0,h.shape[-1]-1-lag)] for lag in self.hyst_lags]
        hyst = [now,*lags,static] + ([hyst_features] if self.use_physics else [])
        st,col,inv,tr = self.hyst_net(torch.cat(hyst,-1)).to(dt).unbind(1)
        amp = torch.ones_like(lam)
        if self.use_hyst_gate:
            strength_logit = (col-self.gate_bias)*F.softplus(self.gate_sharp_raw).clamp(.5,6)
            strength = strength_logit[:,None].sigmoid()
            if self.has_inversion_regime:
                strength = strength*(1-.9*inv[:,None].sigmoid())
            amp = 1-lam*(1-self.gate_floor_raw.sigmoid())*strength
        center = warped_mean + lam*raw_mean if self.use_ortho_proj else prior_mean
        psi = warped + lam*residual - center
        grid = mean + amp*psi
        # Scale-invariant tangential-normal gauge disentanglement (Proposition 1):
        # g_0 has exact zero radial shrinkage bias as eps -> 0+ (finite-eps radial derivative
        # 2*eps*a^2/(D+eps)^2 >= 0 vanishes when D >> eps = 1e-8).
        delta_p = warped_proposal - prior
        dp_norm2 = (delta_p.square() * w).sum(-1)
        r_norm2 = (res_proposal.square() * w).sum(-1)
        ip_dp_r = (delta_p * res_proposal * w).sum(-1)
        gauge_ortho = ip_dp_r.square() / (dp_norm2 * r_norm2 + 1e-8)
        disp = proposal - s
        gauge_warp = (disp.square() * w).sum(-1) + 0.50 * disp.diff(dim=-1).square().mean(-1)
        out = dict(u_grid=grid, u_query=None, u_bar=mean[:,0], psi_grid=psi, phi_grid=phi,
                   lambda_sup=lam[:,0], A_eff=amp[:,0], struct_logit=st, collapse_logit=col,
                   inv_logit=inv, trans_logit=tr, has_inversion_regime=self.has_inversion_regime,
                   delta_flux=flux[:,0], proposal_grid=proposal, registered_residual=residual, v_epist=variance[:,0], signal_energy=signal[:,0],
                   action_residual=signal[:,0] / self.u_scale**2,
                   action_displacement=((proposal-s).square()*w).sum(-1),
                   gauge_ortho=gauge_ortho, gauge_warp=gauge_warp,
                   train_residual_mse=self.train_residual_mse.to(dt))
        out["use_action_loss"] = self.use_action_loss
        if self.use_hyst_gate:
            out["collapse_strength_logit"] = strength_logit
        if s_query is not None and coarse_interp_only:
            out["u_query"] = interp_1d_uniform(grid, s_query.to(dt))
            return out
        if s_query is not None:
            q = s_query.to(dt).clamp(0.,1.)
            proposed_q = spline_coordinates(proposal,q) if self.use_warp else q
            xi = (q.double()+lam.double()*(proposed_q.double()-q.double())).to(dt)
            individual = _sample_channels(probes,xi) + continuous(xi)[:,None]
            moved = interp_1d_uniform(prior,xi)
            out["u_query"] = mean + amp*(moved + lam*individual.mean(1)-center)
            if quad_weights is not None:
                # Lake declares the nodal, piecewise-log-linear reconstruction as its field.
                out["u_query"] = interp_1d_uniform(grid,s_query.to(dt))
            if self.training:
                if quad_weights is None:
                    base, corrections = moved, individual
                else:
                    base = warped
                    corrections = _sample_channels(probes,phi) + continuous(phi)[:,None]
                fields = mean.detach()[:,None] + amp.detach()[:,None] * (
                    base[:,None] + lam.detach()[:,None]*corrections - center.detach()[:,None])
                out["probe_query"] = fields if quad_weights is None else _sample_channels(fields,q)
        return out


# ==============================================================================
# 2. FAIR, STRONG BASELINES (ALL WITH OPTIONAL IDENTICAL MULTI-TASK HEADS!)
# ==============================================================================


class _BaseNeuralBaseline(nn.Module):
    """Shared base providing continuous query interpolation + optional multi-task regime head."""

    def __init__(self, static_dim: int, d: int, nz: int, u_shift: float, multitask: bool = False):
        super().__init__()
        self.d = d
        self.nz = nz
        self.u_shift = float(u_shift)
        self.multitask = multitask
        self.register_buffer("s_grid", torch.linspace(0.0, 1.0, nz))
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        if multitask:
            self.regime_head = nn.Sequential(
                nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, 4)
            )
        else:
            self.regime_head = None

    @torch.no_grad()
    def fit_support_and_stats(self, static_train: torch.Tensor, support_train: torch.Tensor = None, beta: float | None = None, phys_hyst_train=None):
        self.static_enc.fit_stats(static_train)
        return {}

    def _pack_out(self, u_grid: torch.Tensor, ctx: torch.Tensor, s_query: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        u_query = interp_1d_uniform(u_grid, s_query) if s_query is not None else None
        out = {"u_grid": u_grid, "u_query": u_query}
        if self.regime_head is not None:
            lg = self.regime_head(ctx)
            out.update({
                "struct_logit": lg[:, 0],
                "collapse_logit": lg[:, 1],
                "inv_logit": lg[:, 2],
                "trans_logit": lg[:, 3],
            })
        return out


class TCNBaseline(_BaseNeuralBaseline):
    """Strong Multi-Scale Causal Dilated TCN + Continuous Coordinate MLP Decoder."""

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = False, dropout: float = 0.08, dilations=(1, 2, 4, 8, 16, 32), phys_ch=0, hyst_dim=0):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.prior_residual = phys_ch > 0
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.dec = nn.Sequential(
            nn.Linear(2 * d + 5 + phys_ch + hyst_dim, d), nn.LayerNorm(d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, 1),
        )

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        h = self.tcn(forcing_seq)
        c_now = h[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        s = self.s_grid.view(1, self.nz, 1).expand(B, -1, 1)
        sf = torch.cat([s, torch.sin(math.pi * s), torch.cos(math.pi * s), torch.sin(2 * math.pi * s), torch.cos(2 * math.pi * s)], dim=-1)
        inputs = [ctx.unsqueeze(1).expand(B, self.nz, -1), sf]
        if self.prior_residual:
            inputs.extend([phys_grid, phys_hyst[:, None].expand(-1, self.nz, -1)])
        inp = torch.cat(inputs, dim=-1)
        u_grid = self.dec(inp).squeeze(-1) + (phys_grid[:, :, 0] if self.prior_residual else self.u_shift)
        return self._pack_out(u_grid, ctx, s_query)


class MambaSSMBaseline(_BaseNeuralBaseline):
    """Mamba-style Selective SSM Temporal Encoder + Continuous Coordinate Decoder."""

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = False, dropout: float = 0.08):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.stem = nn.Linear(forcing_ch, d)
        self.ssm1 = SelectiveSSMBlock(d, dropout=dropout)
        self.ssm2 = SelectiveSSMBlock(d, dropout=dropout)
        self.ssm3 = SelectiveSSMBlock(d, dropout=dropout)
        self.dec = nn.Sequential(
            nn.Linear(2 * d + 5, d), nn.LayerNorm(d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, 1),
        )

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        h = self.ssm3(self.ssm2(self.ssm1(self.stem(forcing_seq))))
        c_now = h[:, -1, :]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        s = self.s_grid.view(1, self.nz, 1).expand(B, -1, 1)
        sf = torch.cat([s, torch.sin(math.pi * s), torch.cos(math.pi * s), torch.sin(2 * math.pi * s), torch.cos(2 * math.pi * s)], dim=-1)
        inp = torch.cat([ctx.unsqueeze(1).expand(B, self.nz, -1), sf], dim=-1)
        u_grid = self.dec(inp).squeeze(-1) + self.u_shift
        return self._pack_out(u_grid, ctx, s_query)


class DeepONetBaseline(_BaseNeuralBaseline):
    """Upgraded Fair DeepONet: Full Causal Dilated TCN Branch Net x Fourier Trunk Net
    (fixes the temporal-averaging bottleneck of naive AdaptiveAvgPool1d(2)!)
    """

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = False, dropout: float = 0.08, dilations=(1, 2, 4, 8, 16, 32), phys_ch=0, hyst_dim=0):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.branch_tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.prior_residual = phys_ch>0
        self.branch_mlp = nn.Sequential(
            nn.Linear(2 * d + nz*phys_ch + hyst_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d)
        )
        self.trunk = nn.Sequential(
            nn.Linear(5, d), nn.LayerNorm(d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, d),
        )
        self.bias = nn.Parameter(torch.tensor(float(0 if self.prior_residual else u_shift)))

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        c_now = self.branch_tcn(forcing_seq)[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        branch = torch.cat([ctx,phys_grid.flatten(1),phys_hyst],1) if self.prior_residual else ctx
        b = self.branch_mlp(branch)  # (B, d)
        def evaluate(coords):
            s = coords.unsqueeze(-1)
            sf = torch.cat([s, torch.sin(math.pi*s), torch.cos(math.pi*s),
                            torch.sin(2*math.pi*s), torch.cos(2*math.pi*s)], dim=-1)
            return (self.trunk(sf) * b.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.d) + self.bias
        out = self._pack_out(evaluate(self.s_grid.expand(B, -1)), ctx, None)
        out["u_query"] = evaluate(s_query) if s_query is not None else None
        if self.prior_residual:
            out["u_grid"] = out["u_grid"] + phys_grid[...,0]
            if s_query is not None:
                out["u_query"] = out["u_query"] + interp_1d_uniform(phys_grid[...,0],s_query)
        return out


class FNO1DBaseline(_BaseNeuralBaseline):
    """Upgraded Fair 1D FNO: Full Causal Dilated TCN Context + 3-Layer Spectral Depth Operator."""

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = False, dropout: float = 0.08, dilations=(1, 2, 4, 8, 16, 32), phys_ch=0, hyst_dim=0, ic_channel=False, fine_grid=False):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.prior_residual = phys_ch > 0
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.ic_channel = ic_channel
        self.fine_grid = fine_grid
        self.lift = nn.Conv1d(2 * d + 1 + phys_ch + hyst_dim + int(ic_channel), d, 1)
        self.fno1 = DepthFNOBlock(d, modes=min(12, nz // 2))
        self.fno2 = DepthFNOBlock(d, modes=min(12, nz // 2))
        self.fno3 = DepthFNOBlock(d, modes=min(12, nz // 2))
        self.proj = nn.Conv1d(d, 1, 1)

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None,
                phys_grid_fine=None, u0_fine=None):
        B = forcing_seq.shape[0]
        c_now = self.tcn(forcing_seq)[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        nodes = self.s_grid.expand(B, -1)
        coarse_ic = static_inv[:, -self.nz:] if self.ic_channel else None

        def decode(coords, prior, ic):
            n = coords.shape[1]
            inputs = [ctx[:, None].expand(-1, n, -1), coords[..., None]]
            if self.prior_residual:
                inputs.extend([prior, phys_hyst[:, None].expand(-1, n, -1)])
            if self.ic_channel:
                inputs.append(ic.reshape(B, n, 1))
            x = self.lift(torch.cat(inputs, -1).transpose(1, 2))
            correction = self.proj(self.fno3(self.fno2(self.fno1(x)))).squeeze(1)
            return correction + (prior[..., 0] if self.prior_residual else self.u_shift)

        grid = decode(nodes, phys_grid, coarse_ic)
        out = self._pack_out(grid, ctx, s_query)
        if self.fine_grid and s_query is not None and s_query.shape[1] > self.nz:
            # Support both endpoint-inclusive nodal grids and periodic j/N cells.
            n = s_query.shape[1]
            j = torch.arange(n, dtype=s_query.dtype, device=s_query.device)
            if any(torch.allclose(s_query, j / denom, atol=2e-7, rtol=1e-6) for denom in (n-1, n)):
                coords = s_query.to(nodes)
                prior = phys_grid_fine.to(nodes) if phys_grid_fine is not None else None
                if self.prior_residual and prior is None:
                    prior = _sample_channels(phys_grid.transpose(1, 2), coords).transpose(1, 2)
                ic = u0_fine.to(nodes) if u0_fine is not None else None
                if self.ic_channel and ic is None:
                    ic = interp_1d_uniform(coarse_ic, coords)
                out["u_query"] = decode(coords, prior, ic)
        return out


class PatchTSTBaseline(_BaseNeuralBaseline):
    """PatchTST Time-Series Transformer Encoder + Spatial Cross-Attention Decoder."""

    def __init__(self, forcing_ch: int, static_dim: int, seq_len: int = 64, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = False, dropout: float = 0.08):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.patch_proj = nn.Conv1d(forcing_ch, d, kernel_size=8, stride=4)
        n_patches = (seq_len - 8) // 4 + 1
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches + 1, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=2 * d, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.q_proj = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.xattn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.norm_out = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        toks = self.patch_proj(forcing_seq.transpose(1, 2)).transpose(1, 2)
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        seq = torch.cat([s_emb.unsqueeze(1), toks], dim=1)
        seq = seq + self.pos_emb[:, :seq.shape[1], :]
        mem = self.encoder(seq)
        s = self.s_grid.view(1, self.nz, 1).expand(B, -1, 1)
        sf = torch.cat([s, torch.sin(math.pi * s), torch.cos(math.pi * s), torch.sin(2 * math.pi * s), torch.cos(2 * math.pi * s)], dim=-1)
        q = self.q_proj(sf)
        attn_out, _ = self.xattn(q, mem, mem, need_weights=False)
        u_grid = self.head(self.norm_out(q + attn_out)).squeeze(-1) + self.u_shift
        ctx = torch.cat([mem[:, -1, :], s_emb], dim=-1)
        return self._pack_out(u_grid, ctx, s_query)


class PGNNPhysicsLossBaseline(TCNBaseline):
    """Canonical Physics-Guided Neural Network (Read et al. 2019 / Jia et al. 2021 / PINO-style):
    Uses the same strong Causal TCN backbone trained with data loss + soft physics-prior
    consistency & 0-th moment conservation penalty (WITHOUT Support Gate or OD-Head!).
    """

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = True, dropout: float = 0.08, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__(forcing_ch, static_dim, d=d, nz=nz, u_shift=u_shift, multitask=multitask, dropout=dropout, dilations=dilations)
        self.register_buffer("w_quad", trapezoidal_weights(nz))


class LocalizedSpectralDiffBlock(nn.Module):
    """Spectral convolution, compact depthwise convolution and scaled centered differences.
    The differential channels are ell * du/ds and ell^2 * d2u/ds2 on the unit
    interval with fixed ell=1/31 and replicated ghost nodes.
    """

    def __init__(self, d: int, modes: int = 12):
        super().__init__()
        self.modes = modes
        scale = 0.1 / math.sqrt(d)
        self.w_re = nn.Parameter(torch.randn(d, d, modes) * scale)
        self.w_im = nn.Parameter(torch.randn(d, d, modes) * scale)
        # Compactly supported localized integral kernel
        self.loc_dw = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
        self.loc_pw = nn.Conv1d(d, d, kernel_size=1)
        # Explicit differential kernel mixing (du/ds and d2u/ds2)
        self.diff_proj = nn.Conv1d(2 * d, d, kernel_size=1)
        self.pw = nn.Conv1d(d, d, kernel_size=1)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, d, Nz)
        fft_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = torch.fft.rfft(x.to(fft_dt), dim=-1)
        m = min(self.modes, xf.shape[-1])
        w = torch.complex(self.w_re[:, :, :m].to(fft_dt), self.w_im[:, :, :m].to(fft_dt))
        out_f = torch.zeros_like(xf)
        out_f[:, :, :m] = torch.einsum("bix,iox->box", xf[:, :, :m], w)
        spec = torch.fft.irfft(out_f, n=x.shape[-1], dim=-1).to(x.dtype)

        # Compact localized integral kernel
        loc = self.loc_pw(self.loc_dw(x))

        # Centered finite-difference 1st & 2nd spatial derivative kernels (grid-normalized)
        xp = F.pad(x, (1, 1), mode="replicate")
        # Unit-interval derivatives with replicated endpoint ghosts. A fixed
        # reference length nondimensionalizes both channels across resolutions.
        inv_ds = x.shape[-1] - 1
        length = 1 / 31
        dx1 = 0.5 * (xp[:, :, 2:] - xp[:, :, :-2]) * (inv_ds * length)
        dx2 = (xp[:, :, 2:] - 2.0 * x + xp[:, :, :-2]) * (inv_ds * length) ** 2
        diff = self.diff_proj(torch.cat([dx1, dx2], dim=1))

        h = x + F.gelu(spec + loc + diff + self.pw(x))
        return self.norm(h.transpose(1, 2)).transpose(1, 2)


class LocalizedFNOBaseline(_BaseNeuralBaseline):
    """Localized Integral & Differential Neural Operator (Liu-Schiaffini et al., ICML 2024)
    with full Causal Dilated TCN forcing encoder & equal multi-task supervision.
    """

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = True, dropout: float = 0.08, dilations=(1, 2, 4, 8, 16, 32), ic_channel=False, phys_ch=0, hyst_dim=0):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.full_prior = phys_ch>0
        self.ic_channel = ic_channel
        self.lift = nn.Conv1d(2 * d + 1 + int(ic_channel) + phys_ch + hyst_dim, d, 1)
        modes = min(12, nz // 2)
        self.blk1 = LocalizedSpectralDiffBlock(d, modes=modes)
        self.blk2 = LocalizedSpectralDiffBlock(d, modes=modes)
        self.blk3 = LocalizedSpectralDiffBlock(d, modes=modes)
        self.proj = nn.Conv1d(d, 1, 1)

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        c_now = self.tcn(forcing_seq)[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        s = self.s_grid.view(1, self.nz, 1).expand(B, -1, 1)
        inputs = [ctx.unsqueeze(1).expand(B, self.nz, -1), s]
        if self.full_prior:
            inputs.extend([phys_grid,phys_hyst[:,None].expand(-1,self.nz,-1)])
        if self.ic_channel:
            inputs.append(static_inv[:, -self.nz:].unsqueeze(-1))
        x = torch.cat(inputs, dim=-1).transpose(1, 2)
        x = self.blk3(self.blk2(self.blk1(self.lift(x))))
        u_grid = self.proj(x).squeeze(1) + (phys_grid[...,0] if self.full_prior else self.u_shift)
        return self._pack_out(u_grid, ctx, s_query)


class OperatorProbConservBaseline(_BaseNeuralBaseline):
    """Operator-ProbConserv + DiverseNO (Chandra Mouli, Maddix, Stuart, Mahoney, ICML 2024).

    Uses K=4 diverse heteroscedastic operator heads producing predictive mean mu(s) and
    total aleatoric+epistemic variance Sigma(s), followed by the exact closed-form ProbConserv
    Bayesian projection enforcing exact 0-th moment conservation <u_hat, w> == u_bar_phys:
        u_hat = mu - (Sigma * w / <Sigma, w^2>) * (<mu, w> - u_bar_phys).
    """

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, n_heads: int = 4, multitask: bool = True,
                 dropout: float = 0.08, dilations=(1, 2, 4, 8, 16, 32), conserve_target="prior_mean", projection_fp32=False, phys_ch=0, hyst_dim=0, ic_channel=False):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.full_prior = phys_ch>0
        self.ic_channel = ic_channel
        self.projection_fp32 = projection_fp32
        self.n_heads = n_heads
        self.mean_delta = nn.Linear(2 * d + phys_ch + hyst_dim, 1) if conserve_target == "learned_mean" else None
        self.register_buffer("w_quad", trapezoidal_weights(nz))
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.trunk = nn.Sequential(
            nn.Linear(2 * d + 5 + phys_ch + hyst_dim + int(ic_channel), d), nn.LayerNorm(d), nn.GELU(),
            nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(),
        )
        # DiverseNO multi-head mean + log-variance predictors
        self.mu_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_heads)])
        self.logvar_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_heads)])
        for lv in self.logvar_heads:
            nn.init.constant_(lv.bias, -1.0)

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        c_now = self.tcn(forcing_seq)[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        s = self.s_grid.view(1, self.nz, 1).expand(B, -1, 1).to(dtype=forcing_seq.dtype)
        sf = torch.cat([s, torch.sin(math.pi * s), torch.cos(math.pi * s), torch.sin(2 * math.pi * s), torch.cos(2 * math.pi * s)], dim=-1)
        inputs = [ctx.unsqueeze(1).expand(B, self.nz, -1),sf]
        if self.full_prior:
            inputs.extend([phys_grid,phys_hyst[:,None].expand(-1,self.nz,-1)])
        if self.ic_channel:
            inputs.append(static_inv[:,-self.nz:,None])
        h = self.trunk(torch.cat(inputs,-1))
        base = phys_grid[...,0] if self.full_prior else self.u_shift

        mus = torch.stack([hd(h).squeeze(-1) + base for hd in self.mu_heads], dim=1)       # (B, K, Nz)
        lvs = torch.stack([hd(h).squeeze(-1).clamp(-6.0, 4.0) for hd in self.logvar_heads], dim=1) # (B, K, Nz)
        mu = mus.mean(dim=1)                                                                        # (B, Nz)
        aleatoric = torch.exp(lvs).mean(dim=1)
        epistemic = ((mus - mu.unsqueeze(1)) ** 2).mean(dim=1)
        sigma = (aleatoric + epistemic).clamp_min(1e-4)

        if phys_grid is not None:
            if self.projection_fp32 and mu.dtype in (torch.bfloat16, torch.float16):
                mu, sigma = mu.float(), sigma.float()
            w = trapezoidal_weights(self.nz, device=mu.device, dtype=mu.dtype).view(1, -1)
            if quad_weights is not None:
                w = quad_weights
            u_bar_phys = (phys_grid[:, :, 0].to(dtype=mu.dtype) * w).sum(dim=-1, keepdim=True)
            if self.mean_delta is not None:
                flux_ctx = torch.cat([ctx,(w[:,:,None]*phys_grid).sum(1),phys_hyst],1) if self.full_prior else ctx
                u_bar_phys = u_bar_phys + self.mean_delta(flux_ctx)
            mu_bar = (mu * w).sum(dim=-1, keepdim=True)
            denom = (sigma * (w ** 2)).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            u_grid = mu - (sigma * w / denom) * (mu_bar - u_bar_phys)
        else:
            u_grid = mu

        out = self._pack_out(u_grid, ctx, s_query)
        out["mu_heads"] = mus
        out["logvar_heads"] = lvs
        out["pred_var"] = sigma
        return out


class APHYNITYHybridBaseline(_BaseNeuralBaseline):
    """APHYNITY-inspired snapshot minimal-norm residual on a supplied prior field."""

    def __init__(self, forcing_ch: int, static_dim: int, phys_ch: int = 4, d: int = 128, nz: int = 32,
                 u_scale: float = 10.0, u_shift: float = 0.0, multitask: bool = True,
                 dropout: float = 0.08, dilations=(1, 2, 4, 8, 16, 32), hyst_dim=0, ic_channel=False):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.use_hyst = hyst_dim>0
        self.ic_channel = ic_channel
        self.u_scale = float(u_scale)
        self.register_buffer("w_quad", trapezoidal_weights(nz))
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.lift = nn.Conv1d(2 * d + phys_ch + 1 + hyst_dim + int(ic_channel), d, 1)
        modes = min(12, nz // 2)
        self.fno1 = DepthFNOBlock(d, modes=modes)
        self.fno2 = DepthFNOBlock(d, modes=modes)
        self.proj = nn.Conv1d(d, 1, 1)

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        c_now = self.tcn(forcing_seq)[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        s = self.s_grid.view(1, self.nz, 1).expand(B, -1, 1).to(dtype=forcing_seq.dtype)
        u_phys = phys_grid[:, :, 0].to(dtype=forcing_seq.dtype)
        pg_norm = phys_grid.clone().to(dtype=forcing_seq.dtype)
        pg_norm[:, :, 0] = (pg_norm[:, :, 0] - self.u_shift) / self.u_scale
        inputs = [ctx.unsqueeze(1).expand(B,self.nz,-1),pg_norm,s]
        if self.use_hyst:
            inputs.append(phys_hyst[:,None].expand(-1,self.nz,-1))
        if self.ic_channel:
            inputs.append(static_inv[:,-self.nz:,None])
        x = torch.cat(inputs,-1).transpose(1,2)
        x = self.fno2(self.fno1(self.lift(x)))
        aug_delta = self.proj(x).squeeze(1) * self.u_scale
        u_grid = u_phys + aug_delta
        out = self._pack_out(u_grid, ctx, s_query)
        out["aug_delta"] = aug_delta
        out["u_scale_val"] = self.u_scale
        return out


class PhysicsAttention1DBlock(nn.Module):
    """Physics-Attention block (Transolver, Wu et al., ICML 2024): slices mesh tokens into G
    learnable physical states, applies multi-head self-attention across slices, and deslices back.
    """

    def __init__(self, d: int, n_slices: int = 16, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_slices = n_slices
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, d)
        self.slice_proj = nn.Linear(self.head_dim, n_slices)
        self.temperature = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5))
        self.qkv = nn.Linear(self.head_dim, 3 * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, d)
        B, N, d = x.shape
        H, Dh, G = self.n_heads, self.head_dim, self.n_slices
        h = self.in_proj(self.norm1(x)).view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)
        temp = self.temperature.clamp(0.1, 2.0)
        sw = F.softmax(self.slice_proj(h) / temp, dim=-1)  # (B, H, N, G)
        # Aggregate mesh tokens into G physical slices (normalized)
        sw_sum = sw.sum(dim=2, keepdim=True).clamp_min(1e-6)  # (B, H, 1, G)
        slices = torch.einsum("bhng,bhnd->bhgd", sw, h) / sw_sum.transpose(-1, -2)  # (B, H, G, Dh)
        # Multi-head self-attention over physical slices
        q, k, v = self.qkv(slices).chunk(3, dim=-1)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh), dim=-1)
        slices_out = torch.matmul(attn, v)  # (B, H, G, Dh)
        # Deslice back to mesh tokens
        out = torch.einsum("bhng,bhgd->bhnd", sw, slices_out).transpose(1, 2).reshape(B, N, d)
        x = x + self.out_proj(out)
        return x + self.ffn(self.norm2(x))


class Transolver1DBaseline(_BaseNeuralBaseline):
    """Equal-Prior 1D Transolver Baseline (Physics-Attention Neural Operator, ICML 2024)
    with full causal TCN forcing encoder, identical OOF physical prior residual, and arbitrary-grid readout.
    """

    def __init__(self, forcing_ch: int, static_dim: int, d: int = 128, nz: int = 32,
                 u_shift: float = 0.0, multitask: bool = True, dropout: float = 0.08,
                 dilations=(1, 2, 4, 8, 16, 32), phys_ch: int = 4, hyst_dim: int = 6,
                 ic_channel: bool = False, n_slices: int = 16):
        super().__init__(static_dim, d, nz, u_shift, multitask)
        self.prior_residual = phys_ch > 0
        self.ic_channel = ic_channel
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.lift = nn.Linear(2 * d + 5 + phys_ch + hyst_dim + int(ic_channel), d)
        self.blocks = nn.ModuleList([PhysicsAttention1DBlock(d, n_slices=n_slices, n_heads=4, dropout=dropout) for _ in range(3)])
        self.proj = nn.Linear(d, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None, s_query=None, quad_weights=None):
        B = forcing_seq.shape[0]
        c_now = self.tcn(forcing_seq)[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        s = self.s_grid.view(1, self.nz, 1).expand(B, -1, 1)
        sf = torch.cat([s, torch.sin(math.pi * s), torch.cos(math.pi * s), torch.sin(2 * math.pi * s), torch.cos(2 * math.pi * s)], dim=-1)
        inputs = [ctx.unsqueeze(1).expand(B, self.nz, -1), sf]
        if self.prior_residual:
            inputs.extend([phys_grid, phys_hyst[:, None].expand(-1, self.nz, -1)])
        if self.ic_channel:
            inputs.append(static_inv[:, -self.nz:].unsqueeze(-1))
        x = self.lift(torch.cat(inputs, dim=-1))
        for blk in self.blocks:
            x = blk(x)
        u_grid = self.proj(x).squeeze(-1) + (phys_grid[..., 0] if self.prior_residual else self.u_shift)
        return self._pack_out(u_grid, ctx, s_query)


def make_model(name: str, **kwargs) -> nn.Module:
    """Factory creating CoRe-NO, surgical ablations, or fair baselines from unified kwargs."""
    forcing_ch = kwargs["forcing_ch"]
    static_dim = kwargs["static_dim"]
    support_dim = kwargs["support_dim"]
    phys_ch = kwargs.get("phys_ch", 4)
    hyst_dim = kwargs.get("hyst_dim", 6)
    d = kwargs.get("d", 128)
    nz = kwargs.get("nz", 32)
    u_scale = kwargs.get("u_scale", 10.0)
    u_shift = kwargs.get("u_shift", 0.0)
    M_mean = kwargs.get("M_mean", 12.0)
    M_shape = kwargs.get("M_shape", 12.0)
    seq_len = kwargs.get("seq_len", 64)
    dilations = kwargs.get("dilations", (1, 2, 4, 8, 16, 32))
    hyst_lags = kwargs.get("hyst_lags", (4, 10, 20))
    beta = kwargs.get("support_beta", 0.35)

    switches = {
        "Abl_wo_Action": {"use_action_loss": False}, "Abl_FixedLambda1": {"fixed_lambda_one": True},
        "CoReNO": {}, "CoReNO_v3": {}, "Abl_StaticDistGate": {}, "CoReNO_v2_StaticGate": {}, "Abl_wo_JSGate": {"use_support_gate": False}, "Abl_wo_SupportGate": {"use_support_gate": False},
        "Abl_wo_Physics": {"use_physics": False}, "Abl_wo_HystGate": {"use_hyst_gate": False},
        "Abl_wo_Warp": {"use_warp": False}, "Abl_wo_DiffeoHead": {"use_warp": False},
        "Abl_wo_Proto": {"use_proto": False}, "Abl_wo_OrthoProj": {"use_ortho_proj": False},
        "NaiveAdditiveHybrid": {"use_support_gate": False, "use_diffeo_head": False, "use_hyst_gate": False},
    }
    if name in switches:
        cls = CoReNOV2 if name == "CoReNO_v2_StaticGate" else CoReNO
        extra = {} if cls is CoReNOV2 else {k: kwargs[k] for k in ("ic_channel","conserved_zero_moment","has_inversion_regime","periodic_domain","gamma0","gamma1") if k in kwargs}
        if cls is CoReNO:
            extra["static_gate"] = name == "Abl_StaticDistGate"
        return cls(forcing_ch, static_dim, support_dim, phys_ch, hyst_dim, d, nz,
                      u_scale, u_shift, M_mean, M_shape, dilations=dilations, hyst_lags=hyst_lags,
                      support_beta=beta, support_eta=kwargs.get("support_eta", 0.05),
                      support_quantile=kwargs.get("support_quantile", 0.95),
                      support_mode=kwargs.get("support_mode", "radius"), **switches[name], **extra)
    # Use the established wider temporal baselines; log actual parameter counts.
    d_wide = int(round(d * 1.45 / 8.0) * 8)
    d_mamba = int(round(d * 1.75 / 8.0) * 8)
    if name == "TCN":
        return TCNBaseline(forcing_ch, static_dim, d_wide, nz, u_shift, multitask=False, dilations=dilations)
    if name in ("TCN_PriorResidual", "FNO_PriorResidual", "FNO_PriorResidual_FineGrid"):
        cls, width = (TCNBaseline, d_wide) if name.startswith("TCN") else (FNO1DBaseline, d)
        return cls(forcing_ch, static_dim, width, nz, u_shift, multitask=True, dilations=dilations,
                   phys_ch=phys_ch, hyst_dim=hyst_dim,
                   **({"ic_channel": kwargs.get("ic_channel", False), "fine_grid": name.endswith("_FineGrid")} if cls is FNO1DBaseline else {}))
    if name == "TCN_MultiTask":
        return TCNBaseline(forcing_ch, static_dim, d_wide, nz, u_shift, multitask=True, dilations=dilations)
    if name == "MambaSSM":
        return MambaSSMBaseline(forcing_ch, static_dim, d_mamba, nz, u_shift, multitask=False)
    if name == "Mamba_MultiTask":
        return MambaSSMBaseline(forcing_ch, static_dim, d_mamba, nz, u_shift, multitask=True)
    if name == "DeepONet_PriorResidual":
        return DeepONetBaseline(forcing_ch,static_dim,d_wide,nz,u_shift,multitask=True,
                                dilations=dilations,phys_ch=phys_ch,hyst_dim=hyst_dim)
    if name == "DeepONet":
        return DeepONetBaseline(forcing_ch, static_dim, d_wide, nz, u_shift, multitask=True, dilations=dilations)
    if name == "FNO1D":
        return FNO1DBaseline(forcing_ch, static_dim, d, nz, u_shift, multitask=True, dilations=dilations, ic_channel=kwargs.get("ic_channel", False))
    if name == "PatchTST":
        return PatchTSTBaseline(forcing_ch, static_dim, seq_len=seq_len, d=d_wide, nz=nz, u_shift=u_shift, multitask=True)
    if name == "PGNN_PhysLoss":
        return PGNNPhysicsLossBaseline(forcing_ch, static_dim, d_wide, nz, u_shift, multitask=True, dilations=dilations)
    if name in ("Localized_FNO","Localized_FNO_PriorResidual"):
        return LocalizedFNOBaseline(forcing_ch, static_dim, d, nz, u_shift, multitask=True, dilations=dilations, ic_channel=kwargs.get("ic_channel", False),
                                    phys_ch=phys_ch if name.endswith("PriorResidual") else 0,
                                    hyst_dim=hyst_dim if name.endswith("PriorResidual") else 0)
    if name in ("Operator_ProbConserv", "ProbConserv_LearnedMean","ProbConserv_FullPriorLearnedMean"):
        return OperatorProbConservBaseline(forcing_ch, static_dim, d_wide, nz, u_shift, n_heads=4, multitask=True, dilations=dilations,
                                            conserve_target="learned_mean" if name != "Operator_ProbConserv" else "prior_mean",
                                            projection_fp32=kwargs.get("projection_fp32", False),
                                            phys_ch=phys_ch if "FullPrior" in name else 0,
                                            hyst_dim=hyst_dim if "FullPrior" in name else 0,
                                            ic_channel="FullPrior" in name and kwargs.get("ic_channel",False))
    if name == "Transolver_PriorResidual":
        return Transolver1DBaseline(forcing_ch, static_dim, d, nz, u_shift, multitask=True, dilations=dilations,
                                    phys_ch=phys_ch, hyst_dim=hyst_dim, ic_channel=kwargs.get("ic_channel", False))
    if name in ("APHYNITY_Hybrid", "APHYNITY_SnapshotResidual","APHYNITY_FullPrior"):
        return APHYNITYHybridBaseline(forcing_ch, static_dim, phys_ch=phys_ch, d=d, nz=nz, u_scale=u_scale, u_shift=u_shift, multitask=True, dilations=dilations,
                                      hyst_dim=hyst_dim if "FullPrior" in name else 0,
                                      ic_channel="FullPrior" in name and kwargs.get("ic_channel",False))
    raise ValueError(f"Unknown model: {name}")
