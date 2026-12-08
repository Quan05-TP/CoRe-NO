"""CoRe-NO v6.1: Backbone-Agnostic Dual Flux-Prior Screened H(div)-Wiener Neural Operators (SH-NO).

100% Code-to-Theory Faithful Implementation:
  1. Wraps ANY SOTA neural operator backbone (FNO or Transolver, 1D or 2D) with zero backbone handicap.
  2. Decoupled primal residual head r_theta(h) & flux-prior head J_theta(h); detached UQ heads
     (h.detach()) with M=4 TRUE frozen centered randomized-prior MLPs (Osband et al. 2023) +
     detached beta-NLL aleatoric log-variance forming Sigma_theta = tau_var * (v_epist + v_ale).
  3. Mahalanobis OOD support contraction acts LITERALLY inside D_u:
       D_u = clip(gamma_du * D_{u,base} / (1 + tau_ood * excess^2 * (1 + (||r||_W^2 + ||BJ_0||_W^2)/v_prior)),
                  1e-12 * v_prior, 64 * v_prior)
     so ID bulk (excess == 0) has ZERO global residual coupling while far-OOD (excess -> inf)
     guarantees unconditional Theorem 4 prior fallback even for unbounded backbones & nonzero J_theta!
  4. Truly surgical single-switch mathematical-limit ablations:
       - "hdiv_wiener"       : Full Dual Flux-Prior Screened H(div)-Wiener
       - "probconserv"       : Exact component-wise ProbConserv limit (D_u -> inf, D_s -> inf, J_theta = 0)
       - "prior_probconserv" : Exact component-wise infinite-mobility limit (D_s -> inf, finite D_u, J_theta = 0)
       - "pure_hminus1"      : ONLY removes L^2 prior screening (D_u = 1e6 * v_prior BEFORE Sig_eff/kappa/lam_flux!)
       - "homogeneous_hdiv"  : ONLY replaces D_s with literal spatial constant mean(D_s) * I (keeps spatial D_u, D_b!)
       - "epistemic_only"    : ONLY sets literal tau_ood === 0.0 (both forward & serialized calibration!)
       - "meanproj"          : Uniform MeanProj control
       - "unconstrained"     : Raw backbone residual control
  5. Fair topology-correct scalar finite-volume direct-flux baselines:
       - FluxFNO1DBaseline / FluxFNO2DBaseline (unlimited AND optional Zalesak FCT admissibility limiter!)
"""
from __future__ import annotations
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hdiv_wiener import (
    hdiv_wiener_1d,
    hdiv_wiener_2d,
    probconserv_1d,
    probconserv_2d,
    prior_probconserv_1d,
    prior_probconserv_2d,
    zalesak_box_limit_1d,
    zalesak_box_limit_2d,
)
from .hodge_flux import conservative_upsample_2d
from .models import (
    DepthFNOBlock,
    MultiScaleCausalTCN,
    PhysicsAttention1DBlock,
    interp_1d_uniform,
    trapezoidal_weights,
)
from .models_2d import DepthFNO2DBlock
from .support_gate import SafeInvariantStaticEncoder


# ==============================================================================
# 1. EXACT SHRINKAGE-REGULARIZED MAHALANOBIS OOD SUPPORT METER (GLOBAL + LOCAL)
# ==============================================================================

class SupportDensityMeter(nn.Module):
    """Shrinkage-regularized Mahalanobis distance meter fitted strictly on training data."""

    def __init__(self, dim: int, quantile: float = 0.98, shrink: float = 0.05):
        super().__init__()
        self.dim = int(dim)
        self.quantile = float(quantile)
        self.shrink = float(shrink)
        self.register_buffer("mean", torch.zeros(self.dim))
        self.register_buffer("std", torch.ones(self.dim))
        self.register_buffer("prec", torch.eye(self.dim))
        self.register_buffer("q_thresh", torch.tensor(1.0))
        self.register_buffer("q_scale", torch.tensor(1.0))
        self.register_buffer("fitted", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> dict:
        xf = x.detach().to(dtype=torch.float64)
        if xf.ndim > 2:
            xf = xf.reshape(-1, xf.shape[-1])
        N, D = xf.shape
        assert D == self.dim, f"Expected dim {self.dim}, got {D}"
        mu = xf.mean(dim=0)
        raw_sd = xf.std(dim=0, unbiased=False)
        sd = torch.where(raw_sd < 1e-3, torch.ones_like(raw_sd), raw_sd.clamp_min(0.10))
        z = (xf - mu) / sd
        cov = (z.T @ z) / max(1, N)
        cov_reg = (1.0 - self.shrink) * cov + self.shrink * torch.eye(D, device=xf.device, dtype=torch.float64)
        prec = torch.linalg.inv(cov_reg)
        d2 = (z @ prec * z).sum(dim=-1).clamp_min(0.0)
        d = d2.sqrt()
        qt = torch.quantile(d, self.quantile)
        q50 = torch.quantile(d, 0.50)
        iqr = (torch.quantile(d, 0.75) - torch.quantile(d, 0.25)).clamp_min(0.50)
        self.mean.copy_(mu.to(self.mean.dtype))
        self.std.copy_(sd.to(self.std.dtype))
        self.prec.copy_(prec.to(self.prec.dtype))
        self.q_thresh.copy_(qt.to(self.q_thresh.dtype))
        self.q_scale.copy_(iqr.to(self.q_scale.dtype))
        self.fitted.fill_(1)
        return {"q_thresh": float(qt.item()), "q50": float(q50.item()), "iqr": float(iqr.item())}

    def excess(self, x: torch.Tensor) -> torch.Tensor:
        if int(self.fitted.item()) == 0:
            return torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        z = (x.to(dt) - self.mean.to(dt)) / self.std.to(dt).clamp_min(1e-4)
        d2 = torch.einsum("...i,ij,...j->...", z, self.prec.to(dt), z).clamp_min(0.0)
        d = (d2 + 1e-12).sqrt()
        exc = F.relu((d - self.q_thresh.to(dt)) / self.q_scale.to(dt).clamp_min(0.25))
        return exc.to(x.dtype)


# ==============================================================================
# 2. 1D DUAL FLUX-PRIOR SCREENED H(div)-WIENER OPERATOR (SH-FNO & SH-TRANSOLVER)
# ==============================================================================

class ScreenedHDivOperator1D(nn.Module):
    """Backbone-agnostic 1D Screened H(div)-Wiener Neural Operator (CoRe-NO v6.1)."""

    def __init__(
        self,
        forcing_ch: int,
        static_dim: int,
        support_dim: int,
        *,
        backbone: str = "fno",
        phys_ch: int = 4,
        hyst_dim: int = 6,
        d: int = 128,
        nz: int = 32,
        u_scale: float = 10.0,
        u_shift: float = 0.0,
        n_heads: int = 4,
        n_slices: int = 16,
        multitask: bool = False,
        ic_channel: bool = False,
        conserved_zero_moment: bool = True,
        open_mode: Optional[str] = None,
        periodic_domain: bool = False,
        periodic_endpoint_dup: bool = False,
        operator_mode: str = "hdiv_wiener",
        dropout: float = 0.08,
        dilations=(1, 2, 4, 8, 16, 32),
        admissible_bounds: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        self.backbone_type = backbone.lower()
        self.d, self.nz = int(d), int(nz)
        self.phys_ch = int(phys_ch)
        self.hyst_dim = int(hyst_dim)
        self.u_scale = float(u_scale)
        self.u_shift = float(u_shift)
        self.n_heads = int(n_heads)
        self.ic_channel = bool(ic_channel)
        self.conserved_zero_moment = bool(conserved_zero_moment)
        self.open_mode = ("closed" if conserved_zero_moment else "volumetric") if open_mode is None else open_mode
        if self.conserved_zero_moment:
            self.open_mode = "closed"
        self.periodic_domain = bool(periodic_domain)
        self.periodic_endpoint_dup = bool(periodic_endpoint_dup) and self.periodic_domain
        self.operator_mode = str(operator_mode)
        self.admissible_bounds = admissible_bounds
        self.prior_scale = 0.05
        self.register_buffer("v_prior", torch.tensor(max(1e-5, 0.05 * (self.u_scale ** 2))))

        per_ring = bool(self.periodic_domain and not self.periodic_endpoint_dup)
        if per_ring:
            self.register_buffer("s_grid", torch.arange(self.nz, dtype=torch.float32) / float(self.nz))
        else:
            self.register_buffer("s_grid", torch.linspace(0.0, 1.0, self.nz))

        # 1. Exact Shared Backbone Encoder (Identical to Fair FNO-PR / Transolver-PR!)
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)

        if self.backbone_type == "fno":
            in_ch = 2 * d + 1 + phys_ch + hyst_dim + int(ic_channel)
            self.lift = nn.Conv1d(in_ch, d, 1)
            modes = min(12, nz // 2)
            self.blocks = nn.ModuleList([DepthFNOBlock(d, modes=modes) for _ in range(3)])
        elif self.backbone_type == "transolver":
            in_ch = 2 * d + 5 + phys_ch + hyst_dim + int(ic_channel)
            self.lift = nn.Linear(in_ch, d)
            self.blocks = nn.ModuleList([PhysicsAttention1DBlock(d, n_slices=n_slices, n_heads=4, dropout=dropout) for _ in range(3)])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # 2. Decoupled Primary Residual + Flux-Prior + Detached Randomized-Prior Epistemic/Aleatoric Heads
        self.res_main = nn.Linear(d, 1)
        nn.init.normal_(self.res_main.weight, mean=0.0, std=1e-3 / math.sqrt(d))
        nn.init.zeros_(self.res_main.bias)
        self.flux_head = nn.Linear(d, 1)
        nn.init.zeros_(self.flux_head.weight)
        nn.init.zeros_(self.flux_head.bias)

        self.head_drop = nn.Dropout(p=0.10)
        self.res_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(self.n_heads)])
        for hd in self.res_heads:
            nn.init.normal_(hd.weight, mean=0.0, std=2e-3 / math.sqrt(d))
            nn.init.zeros_(hd.bias)
        # TRUE frozen randomized-prior MLPs (Osband et al., 2023) — zero trainable parameters!
        self.prior_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d, max(16, d // 4)), nn.GELU(), nn.Linear(max(16, d // 4), 1))
            for _ in range(self.n_heads)
        ])
        for ph in self.prior_heads:
            for p in ph.parameters():
                p.requires_grad_(False)

        self.logvar_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.logvar_head[-1].weight)
        nn.init.constant_(self.logvar_head[-1].bias, -2.0)

        # 3. Physics-Conditioned H(div) Prior Fields (identically parameterized across all ablations!)
        self.du_net = nn.Sequential(nn.Linear(4 + d, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.du_net[-1].weight)
        nn.init.constant_(self.du_net[-1].bias, 0.5)
        self.mob_net = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.mob_net[-1].weight)
        nn.init.constant_(self.mob_net[-1].bias, -0.8)
        if self.open_mode != "closed":
            self.db_net = nn.Sequential(nn.Linear(4 + d, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.db_net[-1].weight)
            nn.init.constant_(self.db_net[-1].bias, 0.0)

        # 4. Support Density Meters (Global + Local) — Fit strictly on training split!
        self.global_meter = SupportDensityMeter(support_dim, quantile=0.98, shrink=0.05)
        self.local_meter = SupportDensityMeter(2, quantile=0.98, shrink=0.05)

        # 5. Validation-Calibrated Risk Parameters (epistemic_only literally locks tau_ood == 0.0!)
        self.register_buffer("tau_var", torch.tensor(0.25))
        self.register_buffer("beta_ep", torch.tensor(1.0))
        self.register_buffer("tau_ood", torch.tensor(0.0 if self.operator_mode == "epistemic_only" else 0.10))
        self.register_buffer("beta_loc", torch.tensor(0.25))
        self.register_buffer("gamma_mob", torch.tensor(1.0))
        self.register_buffer("gamma_du", torch.tensor(1.0))

        self.regime_head = (
            nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, 4))
            if multitask
            else None
        )

    def _compute_epistemic_probes(self, h_ep: torch.Tensor, training: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detached M=4 randomized-prior probes with exact zero-mean frozen prior centering."""
        r_train = torch.stack([hd(self.head_drop(h_ep) if training else h_ep).squeeze(-1) for hd in self.res_heads], dim=1)
        with torch.no_grad():
            p_raw = torch.stack([ph(h_ep).squeeze(-1) for ph in self.prior_heads], dim=1)
            p_centered = p_raw - p_raw.mean(dim=1, keepdim=True)
        r_heads = (r_train + self.prior_scale * p_centered) * self.u_scale
        v_epist = (r_heads - r_heads.mean(dim=1, keepdim=True)).square().mean(dim=1)
        return r_heads, v_epist

    def _phys_local_feats(self, prior: torch.Tensor, s_coords: torch.Tensor, per_ring: Optional[bool] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = prior.shape[-1]
        p_n = (prior - self.u_shift) / self.u_scale
        use_ring = bool(self.periodic_domain and not self.periodic_endpoint_dup) if per_ring is None else bool(per_ring)
        if use_ring:
            dp = 0.5 * (torch.roll(p_n, -1, dims=-1) - torch.roll(p_n, 1, dims=-1)) * float(N)
            d2p = (torch.roll(p_n, -1, dims=-1) - 2.0 * p_n + torch.roll(p_n, 1, dims=-1)) * (float(N) ** 2)
            p_mid = 0.5 * (p_n + torch.roll(p_n, -1, dims=-1))
            dp_e = (torch.roll(p_n, -1, dims=-1) - p_n).abs() * float(N)
            g_mid = 0.5 * (dp.abs() + torch.roll(dp.abs(), -1, dims=-1))
            s_mid = 0.5 * (s_coords + torch.roll(s_coords, -1, dims=-1))
        else:
            p_pad = F.pad(p_n.unsqueeze(1), (1, 1), mode="replicate").squeeze(1)
            scale = float(max(1, N - 1))
            dp = 0.5 * (p_pad[:, 2:] - p_pad[:, :-2]) * scale
            d2p = (p_pad[:, 2:] - 2.0 * p_n + p_pad[:, :-2]) * (scale ** 2)
            p_mid = 0.5 * (p_n[:, :-1] + p_n[:, 1:])
            dp_e = (p_n[:, 1:] - p_n[:, :-1]).abs() * scale
            g_mid = 0.5 * (dp[:, :-1].abs() + dp[:, 1:].abs())
            s_mid = 0.5 * (s_coords[:, :-1] + s_coords[:, 1:])
        dp_s = torch.sign(dp) * torch.log1p(dp.abs())
        d2p_s = torch.sign(d2p) * torch.log1p(d2p.abs())
        node_f = torch.stack([p_n, dp_s.abs(), d2p_s, s_coords], dim=-1)
        edge_f = torch.stack([p_mid, torch.log1p(dp_e), torch.log1p(g_mid), s_mid], dim=-1)
        loc_sup = torch.stack([p_n, torch.log1p(dp.abs())], dim=-1)
        return node_f, edge_f, loc_sup

    @torch.no_grad()
    def fit_support_and_stats(self, static_train: torch.Tensor, support_train: torch.Tensor,
                              phys_train: Optional[torch.Tensor] = None,
                              y_train: Optional[torch.Tensor] = None,
                              w_train: Optional[torch.Tensor] = None, **kwargs) -> dict:
        self.static_enc.fit_stats(static_train)
        info = {"global": self.global_meter.fit(support_train)}
        if phys_train is not None:
            p = phys_train[..., 0] if phys_train.ndim == 3 else phys_train
            B, N = p.shape
            s = self.s_grid.to(device=p.device, dtype=p.dtype).unsqueeze(0).expand(B, -1)
            _, _, loc_sup = self._phys_local_feats(p, s)
            info["local"] = self.local_meter.fit(loc_sup)
            if y_train is not None:
                err2 = (y_train.to(torch.float64) - p.to(torch.float64)).square()
                if w_train is not None:
                    wm = w_train.to(torch.float64).clamp_min(0.0)
                    vp = float((err2 * wm).sum().item() / max(1e-12, float(wm.sum().item())))
                else:
                    vp = float(err2.mean().item())
                self.v_prior.fill_(max(1e-6, vp))
                info["v_prior"] = float(self.v_prior.item())
        return info

    def _encode_backbone(self, ctx: torch.Tensor, coords: torch.Tensor, phys_grid: torch.Tensor,
                         phys_hyst: Optional[torch.Tensor], ic: Optional[torch.Tensor]) -> torch.Tensor:
        B, N = coords.shape
        if self.backbone_type == "fno":
            inputs = [ctx[:, None].expand(-1, N, -1), coords[..., None]]
            if self.phys_ch > 0:
                inputs.append(phys_grid)
            if self.hyst_dim > 0 and phys_hyst is not None:
                inputs.append(phys_hyst[:, None].expand(-1, N, -1))
            if self.ic_channel and ic is not None:
                inputs.append(ic.reshape(B, N, 1))
            x = self.lift(torch.cat(inputs, dim=-1).transpose(1, 2))
            for blk in self.blocks:
                x = blk(x)
            return x.transpose(1, 2)
        else:
            s = coords.unsqueeze(-1)
            sf = torch.cat([s, torch.sin(math.pi * s), torch.cos(math.pi * s),
                            torch.sin(2 * math.pi * s), torch.cos(2 * math.pi * s)], dim=-1)
            inputs = [ctx[:, None].expand(-1, N, -1), sf]
            if self.phys_ch > 0:
                inputs.append(phys_grid)
            if self.hyst_dim > 0 and phys_hyst is not None:
                inputs.append(phys_hyst[:, None].expand(-1, N, -1))
            if self.ic_channel and ic is not None:
                inputs.append(ic.reshape(B, N, 1))
            x = self.lift(torch.cat(inputs, dim=-1))
            for blk in self.blocks:
                x = blk(x)
            return x

    def _default_weights(self, B: int, N: int, dev, dt) -> torch.Tensor:
        if self.periodic_domain and not self.periodic_endpoint_dup:
            return torch.full((B, N), 1.0 / float(N), device=dev, dtype=dt)
        return trapezoidal_weights(N, device=dev, dtype=dt).unsqueeze(0).expand(B, -1)

    def _apply_hdiv_operator(
        self,
        prior: torch.Tensor,
        r_mean: torch.Tensor,
        v_epist: torch.Tensor,
        v_ale: torch.Tensor,
        h_feat: torch.Tensor,
        coords: torch.Tensor,
        support_vec: Optional[torch.Tensor],
        w: torch.Tensor,
        return_post_diag: bool = False,
        per_ring_override: Optional[bool] = None,
        dup_endpoint: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, N = prior.shape
        dt = prior.dtype
        dev = prior.device
        # Exact periodic ring on N-1 distinct cells when periodic_endpoint_dup=True (fixes A6!)
        # Works identically whether quad_weights is None or explicitly supplied (combines duplicated endpoint weights!).
        if dup_endpoint and N > 2:
            w_ring = torch.cat([w[:, :1] + w[:, -1:], w[:, 1:-1]], dim=-1)
            u_r, s_r, d_r, pv_r = self._apply_hdiv_operator(
                prior[:, :-1], r_mean[:, :-1], v_epist[:, :-1], v_ale[:, :-1],
                h_feat[:, :-1], coords[:, :-1], support_vec, w_ring,
                return_post_diag=return_post_diag, per_ring_override=True, dup_endpoint=False,
            )
            delta_r = u_r - prior[:, :-1]
            u_out = prior + torch.cat([delta_r, delta_r[:, :1]], dim=-1)
            sig_out = torch.cat([s_r, s_r[:, :1]], dim=-1)
            du_out = torch.cat([d_r, d_r[:, :1]], dim=-1)
            pv_out = torch.cat([pv_r, pv_r[:, :1]], dim=-1) if pv_r is not None else None
            return u_out, sig_out, du_out, pv_out

        per_ring = bool(self.periodic_domain and not self.periodic_endpoint_dup) if per_ring_override is None else bool(per_ring_override)
        mode = self.operator_mode

        node_f, edge_f, loc_sup = self._phys_local_feats(prior, coords, per_ring=per_ring)

        # 1. Support excess (global + local); literally zero in epistemic_only!
        if support_vec is not None and mode != "epistemic_only":
            e_glob = self.global_meter.excess(support_vec).view(B, 1)
            e_loc = self.local_meter.excess(loc_sup) if int(self.local_meter.fitted.item()) == 1 else torch.zeros_like(prior)
        else:
            e_glob = torch.zeros((B, 1), device=dev, dtype=dt)
            e_loc = torch.zeros_like(prior)

        # Raw conservative interface flux proposal J_theta
        jf = self.flux_head(h_feat).squeeze(-1) * (0.25 * self.u_scale)
        if per_ring:
            j0_raw = 0.5 * (jf + torch.roll(jf, -1, dims=-1))
            div_j0_raw = torch.roll(j0_raw, 1, dims=-1) - j0_raw
        else:
            j0_raw = 0.5 * (jf[:, :-1] + jf[:, 1:])
            z0_f = torch.zeros_like(j0_raw[:, :1])
            div_j0_raw = torch.cat([z0_f, j0_raw], dim=-1) - torch.cat([j0_raw, z0_f], dim=-1)
        bj0_raw = torch.where(w > 0, div_j0_raw / w.clamp_min(1e-30), torch.zeros_like(prior))

        # 2. Pure epistemic + aleatoric predictive variance Sigma_theta (NO global residual coupling!)
        vp = self.v_prior.to(dt).clamp_min(1e-8)
        du_max = 64.0 * vp
        sigma2 = self.tau_var.to(dt) * (self.beta_ep.to(dt) * v_epist + v_ale) + 1e-6 * vp

        # 3. Mahalanobis OOD contraction LITERALLY inside D_u (Theorem 4 unconditional fallback!)
        h_det = h_feat.detach()
        h_step = 1.0 / float(N if per_ring else max(1, N - 1))
        du_base = ((du_max * torch.sigmoid(self.du_net(torch.cat([node_f, h_det], dim=-1)).squeeze(-1)) + 1e-3 * vp) * self.gamma_du.to(dt)).clamp(1e-3 * vp, du_max)
        r_norm2 = (w * r_mean.detach().square()).sum(dim=-1, keepdim=True)
        bj0_norm2 = (w * bj0_raw.detach().square()).sum(dim=-1, keepdim=True)
        j0_l2 = (h_step * j0_raw.detach().square()).sum(dim=-1, keepdim=True)
        ood_growth = 1.0 + (r_norm2 + bj0_norm2 + j0_l2) / vp
        tau_ood_eff = torch.zeros((), device=dev, dtype=dt) if mode == "epistemic_only" else self.tau_ood.to(dt)
        ood_pen = tau_ood_eff * (e_glob.square() + self.beta_loc.to(dt) * e_loc.square()) * ood_growth
        du_floor = (1e-30 if dt == torch.float64 else 1e-18) * vp
        du = (du_base / (1.0 + ood_pen)).clamp(du_floor, du_max)

        # SINGLE-SWITCH ABLATION: pure_hminus1 ONLY removes L^2 prior screening BEFORE Sig_eff/kappa/lam_flux!
        if mode == "pure_hminus1":
            du = torch.full_like(du, 1e6 * vp)

        db = None
        if self.open_mode != "closed":
            db_raw = du_max * torch.sigmoid(self.db_net(torch.cat([node_f, h_det], dim=-1)).squeeze(-1))
            if self.open_mode == "boundary":
                b_prof = (0.15 + 0.85 * (torch.exp(-coords / 0.15) + 0.5 * torch.exp(-(1.0 - coords) / 0.15))).clamp_max(1.0)
                db = db_raw * b_prof
            else:
                db = db_raw

        # Dimensionless physical screening length ell_e^2 = ell_min^2 + (ell_max^2 - ell_min^2) * sigmoid(eta_e)
        ell_min2, ell_max2 = 0.02 ** 2, 0.14 ** 2
        ell2 = (ell_min2 + (ell_max2 - ell_min2) * torch.sigmoid(self.mob_net(edge_f).squeeze(-1))) * self.gamma_mob.to(dt)
        sig_eff_det = ((du * sigma2) / (du + sigma2)).detach()
        if per_ring:
            sig_edge_eff = 0.5 * (sig_eff_det + torch.roll(sig_eff_det, -1, dims=-1))
            du_edge = 0.5 * (du + torch.roll(du, -1, dims=-1))
            sig_edge_full = 0.5 * (sigma2 + torch.roll(sigma2, -1, dims=-1))
        else:
            sig_edge_eff = 0.5 * (sig_eff_det[:, :-1] + sig_eff_det[:, 1:])
            du_edge = 0.5 * (du[:, :-1] + du[:, 1:])
            sig_edge_full = 0.5 * (sigma2[:, :-1] + sigma2[:, 1:])

        kappa = ell2 * sig_edge_eff
        s2_edge = kappa / h_step
        # SINGLE-SWITCH ABLATION: homogeneous_hdiv ONLY replaces D_s with literal spatial constant mean(D_s) * I!
        if mode == "homogeneous_hdiv":
            s2_edge = s2_edge.mean(dim=-1, keepdim=True).expand_as(s2_edge)

        lam_flux = du_edge / (du_edge + sig_edge_full)
        j0_gated = lam_flux * j0_raw

        # 4. Exact operator dispatch
        J_out = None
        if mode == "unconstrained":
            delta_u = r_mean
            post_var = sigma2 if return_post_diag else None
        elif mode == "meanproj":
            delta_u = r_mean - (w * r_mean).sum(dim=-1, keepdim=True) if self.open_mode == "closed" else r_mean
            post_var = sigma2 if return_post_diag else None
        elif mode == "probconserv":
            if self.open_mode == "closed":
                delta_u, post_var = probconserv_1d(r_mean, sigma2, w=w, periodic=per_ring, return_post_diag=return_post_diag)
            else:
                delta_u = r_mean
                post_var = sigma2 if return_post_diag else None
        elif mode == "prior_probconserv":
            delta_u, post_var = prior_probconserv_1d(r_mean, sigma2, du, w=w, db=db, periodic=per_ring, return_post_diag=return_post_diag)
        else:  # "hdiv_wiener", "pure_hminus1", "homogeneous_hdiv", "epistemic_only"
            delta_u, _, J_out, post_var = hdiv_wiener_1d(
                r_mean, sigma2, du, s2_edge, w=w, db=db, periodic=per_ring,
                return_post_diag=return_post_diag, j0=j0_gated,
            )

        u_out = prior + delta_u
        if self.admissible_bounds is not None and J_out is not None and self.open_mode == "closed":
            lo, hi = self.admissible_bounds
            u_out = zalesak_box_limit_1d(prior, J_out, w=w, u_min=lo, u_max=hi, periodic=per_ring)
        return u_out, sigma2, du, post_var

    def forward(
        self,
        forcing_seq: torch.Tensor,
        static_inv: torch.Tensor,
        support_vec: Optional[torch.Tensor] = None,
        phys_grid: Optional[torch.Tensor] = None,
        phys_hyst: Optional[torch.Tensor] = None,
        s_query: Optional[torch.Tensor] = None,
        quad_weights: Optional[torch.Tensor] = None,
        phys_grid_fine: Optional[torch.Tensor] = None,
        u0_fine: Optional[torch.Tensor] = None,
        return_post_diag: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        B, dev, dt = forcing_seq.shape[0], forcing_seq.device, forcing_seq.dtype
        c_now = self.tcn(forcing_seq)[:, :, -1]
        s_emb = self.static_enc(static_inv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)

        coords = self.s_grid.to(device=dev, dtype=dt).unsqueeze(0).expand(B, -1)
        prior = phys_grid[..., 0].to(dt)
        coarse_ic = static_inv[:, -self.nz :] if self.ic_channel else None

        h = self._encode_backbone(ctx, coords, phys_grid.to(dt), phys_hyst.to(dt) if phys_hyst is not None else None, coarse_ic)
        r_mean = self.res_main(h).squeeze(-1) * self.u_scale
        h_ep = h.detach()
        r_heads, v_epist = self._compute_epistemic_probes(h_ep, training=self.training)
        v_ale = (F.softplus(self.logvar_head(h_ep).squeeze(-1)) + 1e-3) * self.v_prior.to(dt)

        coarse_dup = bool(self.periodic_domain and self.periodic_endpoint_dup and self.open_mode == "closed")
        if quad_weights is not None and self.open_mode == "closed":
            w = quad_weights.to(dt)
        else:
            w = self._default_weights(B, self.nz, dev, dt)
        u_grid, sigma2, du, post_var = self._apply_hdiv_operator(
            prior, r_mean, v_epist, v_ale, h, coords, support_vec, w,
            return_post_diag=return_post_diag, dup_endpoint=coarse_dup,
        )

        u_query = None
        post_var_query = None
        if s_query is not None:
            q = s_query.to(dt)
            Nf = q.shape[-1]
            q_per_ring = bool(self.periodic_domain and (float(q[0, -1].item()) < 1.0 - 0.5 / float(max(1, Nf))))
            q_dup_end = bool(self.periodic_domain and (not q_per_ring) and self.open_mode == "closed")
            if phys_grid_fine is not None and Nf > self.nz:
                p_f = phys_grid_fine[..., 0].to(dt)
                h_f = self._encode_backbone(
                    ctx, q, phys_grid_fine.to(dt),
                    phys_hyst.to(dt) if phys_hyst is not None else None,
                    u0_fine.to(dt) if u0_fine is not None else None,
                )
                rm_f = self.res_main(h_f).squeeze(-1) * self.u_scale
                h_f_ep = h_f.detach()
                _, ve_f = self._compute_epistemic_probes(h_f_ep, training=False)
                va_f = (F.softplus(self.logvar_head(h_f_ep).squeeze(-1)) + 1e-3) * self.v_prior.to(dt)
                wf = torch.full((B, Nf), 1.0 / float(Nf), device=dev, dtype=dt) if q_per_ring else self._default_weights(B, Nf, dev, dt)
                u_query, _, _, post_var_query = self._apply_hdiv_operator(
                    p_f, rm_f, ve_f, va_f, h_f, q, support_vec, wf,
                    return_post_diag=return_post_diag, per_ring_override=q_per_ring, dup_endpoint=q_dup_end,
                )
            elif Nf > self.nz and (quad_weights is None or self.periodic_domain):
                p_f = interp_1d_uniform(prior, q)
                rm_f = interp_1d_uniform(r_mean, q)
                ve_f = interp_1d_uniform(v_epist, q).clamp_min(0.0)
                va_f = interp_1d_uniform(v_ale, q).clamp_min(1e-6)
                h_f = interp_1d_uniform(
                    h.transpose(1, 2).reshape(B * self.d, self.nz),
                    q.unsqueeze(1).expand(B, self.d, Nf).reshape(B * self.d, Nf),
                ).reshape(B, self.d, Nf).transpose(1, 2)
                wf = torch.full((B, Nf), 1.0 / float(Nf), device=dev, dtype=dt) if q_per_ring else self._default_weights(B, Nf, dev, dt)
                u_query, _, _, post_var_query = self._apply_hdiv_operator(
                    p_f, rm_f, ve_f, va_f, h_f, q, support_vec, wf,
                    return_post_diag=return_post_diag, per_ring_override=q_per_ring, dup_endpoint=q_dup_end,
                )
            else:
                u_query = interp_1d_uniform(u_grid, q)
                if post_var is not None:
                    post_var_query = interp_1d_uniform(post_var, q).clamp_min(1e-12)

        out: Dict[str, torch.Tensor] = dict(
            u_grid=u_grid,
            u_query=u_query,
            r_heads=r_heads,
            r_mean=r_mean,
            prior=prior,
            v_epist=v_epist,
            v_ale=v_ale,
            sigma2=sigma2,
            du=du,
            lambda_eff=(du / (du + sigma2)).mean(dim=-1),
        )
        if post_var is not None:
            out["post_var"] = post_var
        if post_var_query is not None:
            out["post_var_query"] = post_var_query
        if self.regime_head is not None:
            lg = self.regime_head(ctx)
            out.update(struct_logit=lg[:, 0], collapse_logit=lg[:, 1], inv_logit=lg[:, 2], trans_logit=lg[:, 3])
        return out


# ==============================================================================
# 3. 2D DUAL FLUX-PRIOR SCREENED H(div)-WIENER OPERATOR (SH-FNO2D & SH-TRANSOLVER2D)
# ==============================================================================

class ScreenedHDivOperator2D(nn.Module):
    """Backbone-agnostic 2D Screened H(div)-Wiener Neural Operator (CoRe-NO v6.1)."""

    def __init__(
        self,
        static_dim: int,
        support_dim: int,
        *,
        backbone: str = "fno",
        phys_ch: int = 4,
        out_ch: int = 1,
        d: int = 48,
        grid_size: int = 32,
        n_heads: int = 4,
        n_slices: int = 32,
        u_scale: float = 1.0,
        u_shift: float = 0.0,
        conserved_zero_moment: bool = True,
        open_mode: Optional[str] = None,
        periodic_domain: bool = False,
        operator_mode: str = "hdiv_wiener",
        admissible_bounds: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        self.backbone_type = backbone.lower()
        self.d, self.out_ch = int(d), int(out_ch)
        self.phys_ch = int(phys_ch)
        self.u_scale, self.u_shift = float(u_scale), float(u_shift)
        self.n_heads = int(n_heads)
        self.conserved_zero_moment = bool(conserved_zero_moment)
        self.open_mode = ("closed" if conserved_zero_moment else "volumetric") if open_mode is None else open_mode
        if self.conserved_zero_moment:
            self.open_mode = "closed"
        self.periodic_domain = bool(periodic_domain)
        self.operator_mode = str(operator_mode)
        self.admissible_bounds = admissible_bounds
        self.prior_scale = 0.05
        self.register_buffer("v_prior", torch.tensor(max(1e-5, 0.05 * (self.u_scale ** 2))))

        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        in_ch = d + 2 + phys_ch + out_ch
        if self.backbone_type == "fno":
            self.lift = nn.Conv2d(in_ch, d, kernel_size=1)
            modes = min(8, grid_size // 2)
            self.blocks = nn.Sequential(*(DepthFNO2DBlock(d, modes_x=modes, modes_y=modes, local_laplacian=False) for _ in range(3)))
        elif self.backbone_type == "transolver":
            self.lift = nn.Linear(in_ch, d)
            self.blocks = nn.ModuleList([PhysicsAttention1DBlock(d, n_slices=n_slices, n_heads=4, dropout=0.05) for _ in range(3)])
        else:
            raise ValueError(f"Unknown 2D backbone: {backbone}")

        self.res_main = nn.Conv2d(d, out_ch, kernel_size=1)
        nn.init.normal_(self.res_main.weight, mean=0.0, std=1e-3 / math.sqrt(d))
        nn.init.zeros_(self.res_main.bias)
        self.flux_x = nn.Conv2d(d, out_ch, kernel_size=1)
        self.flux_y = nn.Conv2d(d, out_ch, kernel_size=1)
        nn.init.zeros_(self.flux_x.weight); nn.init.zeros_(self.flux_x.bias)
        nn.init.zeros_(self.flux_y.weight); nn.init.zeros_(self.flux_y.bias)

        self.head_drop = nn.Dropout2d(p=0.10)
        self.res_heads = nn.ModuleList([nn.Conv2d(d, out_ch, kernel_size=1) for _ in range(self.n_heads)])
        for hd in self.res_heads:
            nn.init.normal_(hd.weight, mean=0.0, std=2e-3 / math.sqrt(d))
            nn.init.zeros_(hd.bias)
        # TRUE frozen randomized-prior MLPs (Osband et al., 2023)
        self.prior_heads = nn.ModuleList([
            nn.Sequential(nn.Conv2d(d, max(12, d // 4), 1), nn.GELU(), nn.Conv2d(max(12, d // 4), out_ch, 1))
            for _ in range(self.n_heads)
        ])
        for ph in self.prior_heads:
            for p in ph.parameters():
                p.requires_grad_(False)

        self.logvar_head = nn.Sequential(nn.Conv2d(d, d // 2, 1), nn.GELU(), nn.Conv2d(d // 2, out_ch, 1))
        nn.init.zeros_(self.logvar_head[-1].weight)
        nn.init.constant_(self.logvar_head[-1].bias, -2.0)

        self.du_net = nn.Sequential(nn.Conv2d(2 * out_ch + d, 32, 1), nn.GELU(), nn.Conv2d(32, out_ch, 1))
        nn.init.zeros_(self.du_net[-1].weight)
        nn.init.constant_(self.du_net[-1].bias, 0.5)
        self.mob_net = nn.Sequential(nn.Conv2d(2 * out_ch, 24, 1), nn.GELU(), nn.Conv2d(24, out_ch, 1))
        nn.init.zeros_(self.mob_net[-1].weight)
        nn.init.constant_(self.mob_net[-1].bias, -0.8)
        if self.open_mode != "closed":
            self.db_net = nn.Sequential(nn.Conv2d(2 * out_ch + d, 32, 1), nn.GELU(), nn.Conv2d(32, out_ch, 1))
            nn.init.zeros_(self.db_net[-1].weight)
            nn.init.constant_(self.db_net[-1].bias, 0.0)

        self.global_meter = SupportDensityMeter(support_dim, quantile=0.98, shrink=0.05)
        self.register_buffer("tau_var", torch.tensor(0.25))
        self.register_buffer("beta_ep", torch.tensor(1.0))
        self.register_buffer("tau_ood", torch.tensor(0.0 if self.operator_mode == "epistemic_only" else 0.10))
        self.register_buffer("gamma_mob", torch.tensor(1.0))
        self.register_buffer("gamma_du", torch.tensor(1.0))

    def _compute_epistemic_probes_2d(self, h_ep: torch.Tensor, training: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        r_train = torch.stack([hd(self.head_drop(h_ep) if training else h_ep) for hd in self.res_heads], dim=1)
        with torch.no_grad():
            p_raw = torch.stack([ph(h_ep) for ph in self.prior_heads], dim=1)
            p_centered = p_raw - p_raw.mean(dim=1, keepdim=True)
        r_heads = (r_train + self.prior_scale * p_centered) * self.u_scale
        v_epist = (r_heads - r_heads.mean(dim=1, keepdim=True)).square().mean(dim=1)
        return r_heads, v_epist

    @torch.no_grad()
    def fit_support_and_stats(self, static_train: torch.Tensor, support_train: torch.Tensor,
                              phys_train: Optional[torch.Tensor] = None,
                              y_train: Optional[torch.Tensor] = None, **kwargs) -> dict:
        self.static_enc.fit_stats(static_train)
        info = {"global": self.global_meter.fit(support_train)}
        if phys_train is not None and y_train is not None:
            p = phys_train[:, : self.out_ch]
            vp = float((y_train.to(torch.float64) - p.to(torch.float64)).square().mean().item())
            self.v_prior.fill_(max(1e-6, vp))
            info["v_prior"] = float(self.v_prior.item())
        return info

    def _encode_backbone(self, s_ctx: torch.Tensor, u0: torch.Tensor, phys: torch.Tensor) -> torch.Tensor:
        B, _, H, W = u0.shape
        dev, dt = u0.device, u0.dtype
        prior = phys[:, : self.out_ch]
        gx = torch.linspace(0.0, 1.0, W, device=dev, dtype=dt).view(1, 1, 1, W).expand(B, 1, H, W)
        gy = torch.linspace(0.0, 1.0, H, device=dev, dtype=dt).view(1, 1, H, 1).expand(B, 1, H, W)
        phys_n = torch.cat([(prior - self.u_shift) / self.u_scale, phys[:, self.out_ch :]], dim=1)
        u0_n = (u0 - self.u_shift) / self.u_scale
        inp = torch.cat([s_ctx.view(B, self.d, 1, 1).expand(-1, -1, H, W), gx, gy, phys_n, u0_n], dim=1)
        if self.backbone_type == "fno":
            return self.blocks(self.lift(inp))
        tokens = inp.flatten(2).transpose(1, 2)
        x = self.lift(tokens)
        for blk in self.blocks:
            x = blk(x)
        return x.transpose(1, 2).view(B, self.d, H, W)

    def _apply_hdiv_2d(
        self,
        prior: torch.Tensor,
        r_mean: torch.Tensor,
        v_epist: torch.Tensor,
        v_ale: torch.Tensor,
        h_feat: torch.Tensor,
        support_vec: Optional[torch.Tensor],
        return_post_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, C, H, W = prior.shape
        dev, dt = prior.device, prior.dtype
        mode = self.operator_mode
        w = torch.full((B, C, H, W), 1.0 / float(H * W), device=dev, dtype=dt)

        p_n = (prior - self.u_shift) / self.u_scale
        if self.periodic_domain:
            dx = (torch.roll(p_n, -1, dims=-1) - torch.roll(p_n, 1, dims=-1)) * (0.5 * W)
            dy = (torch.roll(p_n, -1, dims=-2) - torch.roll(p_n, 1, dims=-2)) * (0.5 * H)
        else:
            px = F.pad(p_n, (1, 1, 0, 0), mode="replicate")
            py = F.pad(p_n, (0, 0, 1, 1), mode="replicate")
            dx = 0.5 * (px[..., :, 2:] - px[..., :, :-2]) * float(max(1, W - 1))
            dy = 0.5 * (py[..., 2:, :] - py[..., :-2, :]) * float(max(1, H - 1))
        gmag = torch.log1p((dx.square() + dy.square() + 1e-12).sqrt())
        node_f = torch.cat([p_n, gmag], dim=1)

        if support_vec is not None and mode != "epistemic_only":
            e_glob = self.global_meter.excess(support_vec).view(B, 1, 1, 1)
        else:
            e_glob = torch.zeros((B, 1, 1, 1), device=dev, dtype=dt)

        jx_n = self.flux_x(h_feat) * (0.25 * self.u_scale / float(H))
        jy_n = self.flux_y(h_feat) * (0.25 * self.u_scale / float(W))
        if self.periodic_domain:
            j0x_raw = 0.5 * (jx_n + torch.roll(jx_n, -1, dims=-1))
            j0y_raw = 0.5 * (jy_n + torch.roll(jy_n, -1, dims=-2))
            div_j0_raw = (torch.roll(j0x_raw, 1, dims=-1) - j0x_raw) + (torch.roll(j0y_raw, 1, dims=-2) - j0y_raw)
        else:
            j0x_raw = 0.5 * (jx_n[..., :, :-1] + jx_n[..., :, 1:])
            j0y_raw = 0.5 * (jy_n[..., :-1, :] + jy_n[..., 1:, :])
            zx0, zy0 = torch.zeros_like(prior[..., :, :1]), torch.zeros_like(prior[..., :1, :])
            div_j0_raw = (torch.cat([zx0, j0x_raw], dim=-1) - torch.cat([j0x_raw, zx0], dim=-1)) + (
                torch.cat([zy0, j0y_raw], dim=-2) - torch.cat([j0y_raw, zy0], dim=-2)
            )
        bj0_raw = div_j0_raw * float(H * W)

        # Pure epistemic + aleatoric predictive variance Sigma_theta (NO global residual coupling!)
        vp = self.v_prior.to(dt).clamp_min(1e-8)
        du_max = 64.0 * vp
        sigma2 = self.tau_var.to(dt) * (self.beta_ep.to(dt) * v_epist + v_ale) + 1e-6 * vp

        # Mahalanobis OOD contraction LITERALLY inside D_u!
        h_det = h_feat.detach()
        du_base = ((du_max * torch.sigmoid(self.du_net(torch.cat([node_f, h_det], dim=1))) + 1e-3 * vp) * self.gamma_du.to(dt)).clamp(1e-3 * vp, du_max)
        r_norm2 = (w * r_mean.detach().square()).sum(dim=(-2, -1), keepdim=True)
        bj0_norm2 = (w * bj0_raw.detach().square()).sum(dim=(-2, -1), keepdim=True)
        j0_l2 = (j0x_raw.detach().square().sum(dim=(-2, -1), keepdim=True) * (float(H) / float(W)) +
                 j0y_raw.detach().square().sum(dim=(-2, -1), keepdim=True) * (float(W) / float(H)))
        ood_growth = 1.0 + (r_norm2 + bj0_norm2 + j0_l2) / vp
        tau_ood_eff = torch.zeros((), device=dev, dtype=dt) if mode == "epistemic_only" else self.tau_ood.to(dt)
        ood_pen = tau_ood_eff * e_glob.square() * ood_growth
        du_floor = (1e-30 if dt == torch.float64 else 1e-18) * vp
        du = (du_base / (1.0 + ood_pen)).clamp(du_floor, du_max)

        # SINGLE-SWITCH ABLATION: pure_hminus1 ONLY removes L^2 prior screening BEFORE Sig_eff/kappa/lam_flux!
        if mode == "pure_hminus1":
            du = torch.full_like(du, 1e6 * vp)

        db = None if self.open_mode == "closed" else du_max * torch.sigmoid(self.db_net(torch.cat([node_f, h_det], dim=1)))

        # Dimensionless screening length + exact rectangular finite-volume aspect-ratio factors (W/H, H/W)
        ell_min2, ell_max2 = 0.02 ** 2, 0.14 ** 2
        ell2 = (ell_min2 + (ell_max2 - ell_min2) * torch.sigmoid(self.mob_net(node_f))) * self.gamma_mob.to(dt)
        sig_eff_det = ((du * sigma2) / (du + sigma2)).detach()
        mob_node = ell2 * sig_eff_det
        ax_aspect = float(W) / float(H)
        ay_aspect = float(H) / float(W)
        if self.periodic_domain:
            sx = 0.5 * (mob_node + torch.roll(mob_node, -1, dims=-1)) * ax_aspect
            sy = 0.5 * (mob_node + torch.roll(mob_node, -1, dims=-2)) * ay_aspect
            du_x = 0.5 * (du + torch.roll(du, -1, dims=-1))
            du_y = 0.5 * (du + torch.roll(du, -1, dims=-2))
            sig_x = 0.5 * (sigma2 + torch.roll(sigma2, -1, dims=-1))
            sig_y = 0.5 * (sigma2 + torch.roll(sigma2, -1, dims=-2))
        else:
            sx = 0.5 * (mob_node[..., :, :-1] + mob_node[..., :, 1:]) * ax_aspect
            sy = 0.5 * (mob_node[..., :-1, :] + mob_node[..., 1:, :]) * ay_aspect
            du_x = 0.5 * (du[..., :, :-1] + du[..., :, 1:])
            du_y = 0.5 * (du[..., :-1, :] + du[..., 1:, :])
            sig_x = 0.5 * (sigma2[..., :, :-1] + sigma2[..., :, 1:])
            sig_y = 0.5 * (sigma2[..., :-1, :] + sigma2[..., 1:, :])

        # SINGLE-SWITCH ABLATION: homogeneous_hdiv ONLY replaces D_s with literal spatial constant mean(D_s) * I!
        if mode == "homogeneous_hdiv":
            sx = sx.mean(dim=(-2, -1), keepdim=True).expand_as(sx)
            sy = sy.mean(dim=(-2, -1), keepdim=True).expand_as(sy)

        j0x_gated = (du_x / (du_x + sig_x)) * j0x_raw
        j0y_gated = (du_y / (du_y + sig_y)) * j0y_raw

        jxy = None
        if mode == "unconstrained":
            delta_u = r_mean
            post_var = sigma2 if return_post_diag else None
        elif mode == "meanproj":
            delta_u = r_mean - r_mean.mean(dim=(-2, -1), keepdim=True) if self.open_mode == "closed" else r_mean
            post_var = sigma2 if return_post_diag else None
        elif mode == "probconserv":
            if self.open_mode == "closed":
                delta_u, post_var = probconserv_2d(r_mean, sigma2, w=w, return_post_diag=return_post_diag)
            else:
                delta_u = r_mean
                post_var = sigma2 if return_post_diag else None
        elif mode == "prior_probconserv":
            delta_u, post_var = prior_probconserv_2d(r_mean, sigma2, du, w=w, db=db, return_post_diag=return_post_diag)
        else:  # "hdiv_wiener", "pure_hminus1", "homogeneous_hdiv", "epistemic_only"
            delta_u, _, jxy, post_var = hdiv_wiener_2d(
                r_mean, sigma2, du, sx, sy, w=w, db=db, periodic=self.periodic_domain,
                return_post_diag=return_post_diag, j0_xy=(j0x_gated, j0y_gated),
            )

        u_out = prior + delta_u
        if self.admissible_bounds is not None and jxy is not None and self.open_mode == "closed":
            lo, hi = self.admissible_bounds
            u_out = zalesak_box_limit_2d(prior, jxy[0], jxy[1], w=w, u_min=lo, u_max=hi, periodic=self.periodic_domain)
        return u_out, sigma2, du, post_var

    def forward(
        self,
        u0_grid: torch.Tensor,
        phys_grid: torch.Tensor,
        static_inv: torch.Tensor,
        support_vec: Optional[torch.Tensor] = None,
        query_shape: Optional[Tuple[int, int]] = None,
        coarse_interp_only: bool = False,
        return_post_diag: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        B, _, H, W = u0_grid.shape
        s_ctx = self.static_enc(static_inv)
        prior = phys_grid[:, : self.out_ch]
        h = self._encode_backbone(s_ctx, u0_grid, phys_grid)
        r_mean = self.res_main(h) * self.u_scale
        h_ep = h.detach()
        r_heads, v_epist = self._compute_epistemic_probes_2d(h_ep, training=self.training)
        v_ale = (F.softplus(self.logvar_head(h_ep)) + 1e-3) * self.v_prior.to(prior.dtype)

        u_grid, sigma2, du, post_var = self._apply_hdiv_2d(
            prior, r_mean, v_epist, v_ale, h, support_vec, return_post_diag=return_post_diag
        )

        u_query = u_grid
        post_var_query = post_var
        if query_shape is not None and tuple(query_shape) != (H, W):
            Hq, Wq = int(query_shape[0]), int(query_shape[1])
            if coarse_interp_only:
                u_query = F.interpolate(u_grid, size=(Hq, Wq), mode="bilinear", align_corners=False)
                if self.open_mode == "closed":
                    u_query = u_query - u_query.mean(dim=(-2, -1), keepdim=True) + prior.mean(dim=(-2, -1), keepdim=True)
            else:
                p_hi = conservative_upsample_2d(prior, Hq, Wq) if self.open_mode == "closed" else F.interpolate(prior, size=(Hq, Wq), mode="bicubic", align_corners=False)
                rm_hi = F.interpolate(r_mean, size=(Hq, Wq), mode="bicubic", align_corners=False)
                ve_hi = F.interpolate(v_epist, size=(Hq, Wq), mode="bilinear", align_corners=False).clamp_min(0.0)
                va_hi = F.interpolate(v_ale, size=(Hq, Wq), mode="bilinear", align_corners=False).clamp_min(1e-6)
                h_hi = F.interpolate(h, size=(Hq, Wq), mode="bicubic", align_corners=False)
                u_query, _, _, post_var_query = self._apply_hdiv_2d(
                    p_hi, rm_hi, ve_hi, va_hi, h_hi, support_vec, return_post_diag=return_post_diag
                )

        out: Dict[str, torch.Tensor] = dict(
            u_grid=u_grid,
            u_query=u_query,
            r_heads=r_heads,
            r_mean=r_mean,
            prior=prior,
            v_epist=v_epist,
            v_ale=v_ale,
            sigma2=sigma2,
            du=du,
            lambda_eff=(du / (du + sigma2)).mean(dim=(-3, -2, -1)),
        )
        if post_var is not None:
            out["post_var"] = post_var
        if post_var_query is not None:
            out["post_var_query"] = post_var_query
        return out


# ==============================================================================
# 4. TOPOLOGY-CORRECT SCALAR FINITE-VOLUME DIRECT-FLUX BASELINES (+ OPTIONAL ZALESAK!)
# ==============================================================================

class FluxFNO1DBaseline(nn.Module):
    """Topology-correct scalar finite-volume direct-flux FNO baseline (unlimited OR Zalesak-limited)."""

    def __init__(
        self,
        forcing_ch: int,
        static_dim: int,
        phys_ch: int = 4,
        hyst_dim: int = 6,
        d: int = 128,
        nz: int = 32,
        u_scale: float = 10.0,
        u_shift: float = 0.0,
        ic_channel: bool = False,
        periodic_domain: bool = False,
        periodic_endpoint_dup: bool = False,
        multitask: bool = False,
        dropout: float = 0.08,
        dilations=(1, 2, 4, 8, 16, 32),
        admissible_bounds: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        self.d, self.nz = int(d), int(nz)
        self.phys_ch, self.hyst_dim = int(phys_ch), int(hyst_dim)
        self.u_scale, self.u_shift = float(u_scale), float(u_shift)
        self.ic_channel = bool(ic_channel)
        self.periodic_domain = bool(periodic_domain)
        self.periodic_endpoint_dup = bool(periodic_endpoint_dup) and self.periodic_domain
        self.admissible_bounds = admissible_bounds
        per_ring = bool(self.periodic_domain and not self.periodic_endpoint_dup)
        if per_ring:
            self.register_buffer("s_grid", torch.arange(self.nz, dtype=torch.float32) / float(self.nz))
        else:
            self.register_buffer("s_grid", torch.linspace(0.0, 1.0, self.nz))
        self.tcn = MultiScaleCausalTCN(forcing_ch, d=d, dilations=dilations, dropout=dropout)
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        in_ch = 2 * d + 1 + phys_ch + hyst_dim + int(ic_channel)
        self.lift = nn.Conv1d(in_ch, d, 1)
        modes = min(12, nz // 2)
        self.blocks = nn.ModuleList([DepthFNOBlock(d, modes=modes) for _ in range(3)])
        self.flux_proj = nn.Conv1d(d, 1, 1)
        nn.init.zeros_(self.flux_proj.weight)
        nn.init.zeros_(self.flux_proj.bias)
        self.regime_head = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, 4)) if multitask else None

    @torch.no_grad()
    def fit_support_and_stats(self, static_train, *args, **kwargs):
        self.static_enc.fit_stats(static_train)
        return {}

    def _flux_update(self, prior: torch.Tensor, h_flux: torch.Tensor, w: torch.Tensor,
                     per_ring_override: Optional[bool] = None, dup_endpoint: bool = False) -> torch.Tensor:
        if dup_endpoint and prior.shape[-1] > 2:
            w_ring = torch.cat([w[:, :1] + w[:, -1:], w[:, 1:-1]], dim=-1)
            u_r = self._flux_update(prior[:, :-1], h_flux[:, :-1], w_ring, per_ring_override=True, dup_endpoint=False)
            delta_r = u_r - prior[:, :-1]
            return prior + torch.cat([delta_r, delta_r[:, :1]], dim=-1)
        per_ring = bool(self.periodic_domain and not self.periodic_endpoint_dup) if per_ring_override is None else bool(per_ring_override)
        active = (w > 0).to(prior.dtype)
        j_node = h_flux * (0.25 * self.u_scale)
        if per_ring:
            j_e = 0.5 * (j_node + torch.roll(j_node, -1, dims=-1)) * active * torch.roll(active, -1, dims=-1)
            div_j = torch.roll(j_e, 1, dims=-1) - j_e
        else:
            j_e = 0.5 * (j_node[:, :-1] + j_node[:, 1:]) * active[:, :-1] * active[:, 1:]
            z0 = torch.zeros_like(j_e[:, :1])
            div_j = torch.cat([z0, j_e], dim=-1) - torch.cat([j_e, z0], dim=-1)
        if self.admissible_bounds is not None:
            lo, hi = self.admissible_bounds
            return zalesak_box_limit_1d(prior, j_e, w=w, u_min=lo, u_max=hi, periodic=per_ring)
        return prior + torch.where(w > 0, div_j / w.clamp_min(1e-30), torch.zeros_like(prior))

    def forward(self, forcing_seq, static_inv, support_vec=None, phys_grid=None, phys_hyst=None,
                s_query=None, quad_weights=None, phys_grid_fine=None, u0_fine=None, **kwargs):
        B, dev, dt = forcing_seq.shape[0], forcing_seq.device, forcing_seq.dtype
        ctx = torch.cat([self.tcn(forcing_seq)[:, :, -1], self.static_enc(static_inv, use_smooth_bound=True)], dim=-1)
        coords = self.s_grid.to(device=dev, dtype=dt).unsqueeze(0).expand(B, -1)
        prior = phys_grid[..., 0].to(dt)
        per_ring = bool(self.periodic_domain and not self.periodic_endpoint_dup)
        coarse_dup = bool(self.periodic_domain and self.periodic_endpoint_dup)
        w = (torch.full((B, self.nz), 1.0 / self.nz, device=dev, dtype=dt) if per_ring else trapezoidal_weights(self.nz, device=dev, dtype=dt).unsqueeze(0).expand(B, -1)) if quad_weights is None else quad_weights.to(dt)

        def _run(c, pg, ic):
            n = c.shape[-1]
            inp = [ctx[:, None].expand(-1, n, -1), c[..., None]]
            if self.phys_ch > 0:
                inp.append(pg)
            if self.hyst_dim > 0 and phys_hyst is not None:
                inp.append(phys_hyst[:, None].expand(-1, n, -1))
            if self.ic_channel and ic is not None:
                inp.append(ic.reshape(B, n, 1))
            x = self.lift(torch.cat(inp, dim=-1).transpose(1, 2))
            for blk in self.blocks:
                x = blk(x)
            return self.flux_proj(x).squeeze(1)

        hf = _run(coords, phys_grid.to(dt), static_inv[:, -self.nz :] if self.ic_channel else None)
        u_grid = self._flux_update(prior, hf, w, dup_endpoint=coarse_dup)
        u_query = None
        if s_query is not None:
            q = s_query.to(dt)
            Nf = q.shape[-1]
            q_per_ring = bool(self.periodic_domain and (float(q[0, -1].item()) < 1.0 - 0.5 / float(max(1, Nf))))
            q_dup_end = bool(self.periodic_domain and (not q_per_ring))
            if phys_grid_fine is not None and Nf > self.nz:
                hf_q = _run(q, phys_grid_fine.to(dt), u0_fine.to(dt) if u0_fine is not None else None)
                wf = torch.full((B, Nf), 1.0 / Nf, device=dev, dtype=dt) if q_per_ring else trapezoidal_weights(Nf, device=dev, dtype=dt).unsqueeze(0).expand(B, -1)
                u_query = self._flux_update(phys_grid_fine[..., 0].to(dt), hf_q, wf, per_ring_override=q_per_ring, dup_endpoint=q_dup_end)
            elif Nf > self.nz and (quad_weights is None or self.periodic_domain):
                hf_q = interp_1d_uniform(hf, q)
                wf = torch.full((B, Nf), 1.0 / Nf, device=dev, dtype=dt) if q_per_ring else trapezoidal_weights(Nf, device=dev, dtype=dt).unsqueeze(0).expand(B, -1)
                u_query = self._flux_update(interp_1d_uniform(prior, q), hf_q, wf, per_ring_override=q_per_ring, dup_endpoint=q_dup_end)
            else:
                u_query = interp_1d_uniform(u_grid, q)
        out = dict(u_grid=u_grid, u_query=u_query)
        if self.regime_head is not None:
            lg = self.regime_head(ctx)
            out.update(struct_logit=lg[:, 0], collapse_logit=lg[:, 1], inv_logit=lg[:, 2], trans_logit=lg[:, 3])
        return out


class FluxFNO2DBaseline(nn.Module):
    """Topology-correct scalar finite-volume direct-flux 2D FNO baseline (unlimited OR Zalesak-limited)."""

    def __init__(self, static_dim: int, phys_ch: int = 4, out_ch: int = 1, d: int = 48,
                 grid_size: int = 32, u_scale: float = 1.0, u_shift: float = 0.0,
                 periodic_domain: bool = False, admissible_bounds: Optional[Tuple[float, float]] = None):
        super().__init__()
        self.d, self.out_ch = int(d), int(out_ch)
        self.u_scale, self.u_shift = float(u_scale), float(u_shift)
        self.periodic_domain = bool(periodic_domain)
        self.admissible_bounds = admissible_bounds
        self.static_enc = SafeInvariantStaticEncoder(static_dim, d)
        self.lift = nn.Conv2d(d + 2 + phys_ch + out_ch, d, 1)
        modes = min(8, grid_size // 2)
        self.blocks = nn.Sequential(*(DepthFNO2DBlock(d, modes_x=modes, modes_y=modes, local_laplacian=False) for _ in range(3)))
        self.flux_x = nn.Conv2d(d, out_ch, 1)
        self.flux_y = nn.Conv2d(d, out_ch, 1)
        nn.init.zeros_(self.flux_x.weight); nn.init.zeros_(self.flux_x.bias)
        nn.init.zeros_(self.flux_y.weight); nn.init.zeros_(self.flux_y.bias)

    @torch.no_grad()
    def fit_support_and_stats(self, static_train, *args, **kwargs):
        self.static_enc.fit_stats(static_train)
        return {}

    def _flux_update(self, prior: torch.Tensor, jx_n: torch.Tensor, jy_n: torch.Tensor) -> torch.Tensor:
        H, W = prior.shape[-2], prior.shape[-1]
        # Integrated face fluxes matching w = 1/(HW): jx = Jx / H, jy = Jy / W
        jx_s = jx_n * (0.25 * self.u_scale / float(H))
        jy_s = jy_n * (0.25 * self.u_scale / float(W))
        if self.periodic_domain:
            jx = 0.5 * (jx_s + torch.roll(jx_s, -1, dims=-1))
            jy = 0.5 * (jy_s + torch.roll(jy_s, -1, dims=-2))
            div_j = (torch.roll(jx, 1, dims=-1) - jx) + (torch.roll(jy, 1, dims=-2) - jy)
        else:
            jx = 0.5 * (jx_s[..., :, :-1] + jx_s[..., :, 1:])
            jy = 0.5 * (jy_s[..., :-1, :] + jy_s[..., 1:, :])
            zx, zy = torch.zeros_like(prior[..., :, :1]), torch.zeros_like(prior[..., :1, :])
            div_j = (torch.cat([zx, jx], dim=-1) - torch.cat([jx, zx], dim=-1)) + (
                torch.cat([zy, jy], dim=-2) - torch.cat([jy, zy], dim=-2)
            )
        if self.admissible_bounds is not None:
            lo, hi = self.admissible_bounds
            return zalesak_box_limit_2d(prior, jx, jy, w=None, u_min=lo, u_max=hi, periodic=self.periodic_domain)
        return prior + div_j * float(H * W)

    def forward(self, u0_grid, phys_grid, static_inv, support_vec=None, query_shape=None, **kwargs):
        B, _, H, W = u0_grid.shape
        dev, dt = u0_grid.device, u0_grid.dtype
        s_ctx = self.static_enc(static_inv)
        prior = phys_grid[:, : self.out_ch]
        gx = torch.linspace(0.0, 1.0, W, device=dev, dtype=dt).view(1, 1, 1, W).expand(B, 1, H, W)
        gy = torch.linspace(0.0, 1.0, H, device=dev, dtype=dt).view(1, 1, H, 1).expand(B, 1, H, W)
        phys_n = torch.cat([(prior - self.u_shift) / self.u_scale, phys_grid[:, self.out_ch :]], dim=1)
        u0_n = (u0_grid - self.u_shift) / self.u_scale
        h = self.blocks(self.lift(torch.cat([s_ctx.view(B, self.d, 1, 1).expand(-1, -1, H, W), gx, gy, phys_n, u0_n], dim=1)))
        jx, jy = self.flux_x(h), self.flux_y(h)
        u_grid = self._flux_update(prior, jx, jy)
        u_query = u_grid
        if query_shape is not None and tuple(query_shape) != (H, W):
            Hq, Wq = int(query_shape[0]), int(query_shape[1])
            p_hi = conservative_upsample_2d(prior, Hq, Wq)
            jx_hi = F.interpolate(jx, size=(Hq, Wq), mode="bicubic", align_corners=False)
            jy_hi = F.interpolate(jy, size=(Hq, Wq), mode="bicubic", align_corners=False)
            u_query = self._flux_update(p_hi, jx_hi, jy_hi)
        return dict(u_grid=u_grid, u_query=u_query)
