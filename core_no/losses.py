"""Unified Domain-Agnostic Multi-Task Losses for CoRe-NO and Fair Multi-Task Baselines.

Combines:
  1. Field regression loss (Smooth-L1 / Huber on arbitrary sparse query points s_query)
  2. Sobolev H^1 spatial gradient loss (prevents front smearing!)
  3. Differentiable soft-argmax moving-front localization loss
  4. Hysteretic regime & transition focal BCE (supervises end-to-end differentiable A_theta!)
  5. PGNN soft physics-consistency & 0-th moment penalty (for the PGNN_PhysLoss baseline)
"""
from __future__ import annotations
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .models import LAMBDA_ACT, interp_1d_uniform

def compute_coreno_loss(
    out: Dict[str, torch.Tensor],
    s_query: torch.Tensor,                      # (B, K) in [0, 1], sorted ascending per valid mask
    y_query: torch.Tensor,                      # (B, K)
    mask: torch.Tensor,                         # (B, K) float 0/1
    lbl_valid: Optional[torch.Tensor] = None,   # (B,) 0/1
    lbl_struct: Optional[torch.Tensor] = None,  # (B,) 0/1 structured front regime
    lbl_collapse: Optional[torch.Tensor] = None,# (B,) 0/1 collapsed/homogeneous regime
    lbl_inv: Optional[torch.Tensor] = None,     # (B,) 0/1 inverted regime (if applicable)
    lbl_trans: Optional[torch.Tensor] = None,   # (B,) 0/1 transition window
    lbl_front_s: Optional[torch.Tensor] = None, # (B,) normalized front location in [0, 1]
    point_weights: Optional[torch.Tensor] = None,
    use_multitask: bool = True,
    huber_beta: float = 0.5,
    w_grad: float = 0.12,
    w_front: float = 0.08,
    w_regime: float = 0.10,
    front_temp: float = 8.0,
    lambda_act: float = LAMBDA_ACT,
) -> torch.Tensor:
    """Balanced domain-agnostic loss shared identically between CoRe-NO and Multi-Task Baselines."""
    pred = out["u_query"] if out.get("u_query") is not None else interp_1d_uniform(out["u_grid"], s_query)
    w = mask if point_weights is None else (mask * point_weights)
    l_field = (F.smooth_l1_loss(pred, y_query, beta=huber_beta, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
    if "gauge_ortho" in out and out.get("use_action_loss", True) and lambda_act > 0.0:
        # Scale-consistent zero-bias tangential-normal gauge loss (Proposition 1):
        # matches the smooth-L1 data loss scale via frozen training OOF prior MSE,
        # without ever biasing the residual amplitude ||r||_w.
        tr_mse = out.get("train_residual_mse", pred.new_tensor(1.0)).to(pred.dtype)
        sigma_r = tr_mse.clamp_min(1e-10).sqrt()
        loss_scale = torch.minimum(sigma_r, tr_mse / (2.0 * huber_beta)).clamp(1e-4, 2.0)
        l_field = l_field + lambda_act * loss_scale * (0.5 * out["gauge_ortho"] + out["gauge_warp"]).mean()
    elif "action_residual" in out and out.get("use_action_loss", True) and lambda_act > 0.0:
        l_field = l_field + lambda_act * (out["action_residual"] + out["action_displacement"]).mean()
    if "probe_query" in out:
        probes = out["probe_query"]
        bag = torch.empty_like(probes[:, :, :1]).exponential_() * w[:, None]
        errors = F.smooth_l1_loss(probes, y_query[:, None].expand_as(probes), beta=huber_beta, reduction="none")
        l_field = l_field + .12*(bag*errors).sum()/bag.sum().clamp_min(1.)
    if not use_multitask:
        return l_field

    total = l_field

    # 2. Sobolev H^1 spatial gradient loss (uses |du/ds| to work for both +/- signs of fronts!)
    ds = s_query[:, 1:] - s_query[:, :-1]
    pair_ok = (mask[:, 1:] > 0.5) & (mask[:, :-1] > 0.5) & (ds >= 0.005) & (ds <= 0.35)
    g_obs = (y_query[:, 1:] - y_query[:, :-1]) / ds.clamp_min(0.005)
    g_pred = (pred[:, 1:] - pred[:, :-1]) / ds.clamp_min(0.005)
    g_mask = pair_ok.float()
    if lbl_valid is not None:
        g_mask = g_mask * lbl_valid.unsqueeze(1)
    if g_mask.sum() > 0:
        # Scale gradient by typical domain span (~0.1) so gradient loss matches field scale
        l_grad = (F.smooth_l1_loss(g_pred * 0.1, g_obs * 0.1, beta=huber_beta, reduction="none") * g_mask).sum() / g_mask.sum().clamp_min(1.0)
        total = total + w_grad * l_grad

    # 3. Differentiable soft-argmax moving-front localization loss on structured profiles
    if lbl_struct is not None and lbl_front_s is not None:
        struct_m = (lbl_struct > 0.5) & (lbl_front_s > 0.02) & (lbl_front_s < 0.98) & (pair_ok.sum(dim=1) >= 2)
        if lbl_valid is not None:
            struct_m = struct_m & (lbl_valid > 0.5)
        if struct_m.any():
            # Peak |du/ds| locates interface regardless of front polarity!
            g_mag = g_pred[struct_m].abs()
            g_masked = torch.where(pair_ok[struct_m], g_mag, torch.full_like(g_mag, -1e4))
            sm = 0.5 * (s_query[struct_m, 1:] + s_query[struct_m, :-1])
            w_soft = F.softmax(g_masked * front_temp / (g_mag.detach().amax(dim=1, keepdim=True).clamp_min(1.0)), dim=1)
            s_front_pred = (w_soft * sm).sum(dim=1)
            l_front = F.smooth_l1_loss(s_front_pred, lbl_front_s[struct_m], beta=0.05)
            total = total + w_front * l_front

    # 4. Hysteretic regime & transition losses (only if model outputs logits)
    if "struct_logit" in out and lbl_struct is not None:
        vm = lbl_valid if lbl_valid is not None else torch.ones_like(lbl_struct)
        vsum = vm.sum().clamp_min(1.0)
        l_st = (F.binary_cross_entropy_with_logits(out["struct_logit"], lbl_struct, reduction="none") * vm).sum() / vsum
        l_reg = l_st
        if lbl_collapse is not None:
            w_c = torch.where(lbl_collapse > 0.5, 2.2, 1.0) * vm
            l_col = (F.binary_cross_entropy_with_logits(out["collapse_logit"], lbl_collapse, reduction="none") * w_c).sum() / w_c.sum().clamp_min(1.0)
            l_reg = l_reg + l_col
        if lbl_inv is not None and out.get('has_inversion_regime', True) and (out.get('has_inversion_regime', False) or lbl_inv.sum() > 0):
            w_i = torch.where(lbl_inv > 0.5, 2.5, 1.0) * vm
            l_inv = (F.binary_cross_entropy_with_logits(out["inv_logit"], lbl_inv, reduction="none") * w_i).sum() / w_i.sum().clamp_min(1.0)
            l_reg = l_reg + 0.5 * l_inv
        if lbl_trans is not None and lbl_trans.sum() > 0:
            pt = torch.sigmoid(out["trans_logit"])
            p_true = torch.where(lbl_trans > 0.5, pt, 1.0 - pt)
            fw = ((1.0 - p_true) ** 1.5) * torch.where(lbl_trans > 0.5, 2.5, 1.0) * vm
            l_tr = (F.binary_cross_entropy_with_logits(out["trans_logit"], lbl_trans, reduction="none") * fw).sum() / fw.sum().clamp_min(1.0)
            l_reg = l_reg + 0.6 * l_tr
        total = total + w_regime * l_reg

    return total


def compute_pgnn_loss(
    out: Dict[str, torch.Tensor],
    phys_grid: torch.Tensor,
    w_quad: torch.Tensor,
    s_query: torch.Tensor,
    y_query: torch.Tensor,
    mask: torch.Tensor,
    w_phys_cons: float = 0.08,
    w_moment: float = 0.08,
    **kwargs,
) -> torch.Tensor:
    """PGNN / PINO-style soft physics-regularized loss (Read/Jia canonical baseline)."""
    base = compute_coreno_loss(out, s_query, y_query, mask, **kwargs)
    u_pred_g = out["u_grid"]
    u_phys_0 = phys_grid[:, :, 0]
    w = w_quad.reshape(-1, w_quad.shape[-1]).to(dtype=u_pred_g.dtype)
    # Soft physics profile consistency + 0-th moment energy penalty
    l_cons = F.smooth_l1_loss(u_pred_g, u_phys_0, beta=1.0)
    m_pred = (u_pred_g * w).sum(dim=-1)
    m_phys = (u_phys_0 * w).sum(dim=-1)
    l_mom = F.smooth_l1_loss(m_pred, m_phys, beta=1.0)
    return base + w_phys_cons * l_cons + w_moment * l_mom


def compute_probconserv_loss(
    out: Dict[str, torch.Tensor],
    s_query: torch.Tensor,
    y_query: torch.Tensor,
    mask: torch.Tensor,
    w_nll: float = 0.04,
    w_div: float = 0.005,
    **kwargs,
) -> torch.Tensor:
    """Operator-ProbConserv + DiverseNO loss (Chandra Mouli et al., ICML 2024):
    Equal multi-task supervision on the ProbConserv-projected field + heteroscedastic Gaussian NLL
    on the K unprojected diverse heads + gentle inter-head diversity regularization.
    """
    base = compute_coreno_loss(out, s_query, y_query, mask, **kwargs)
    mus = out["mu_heads"]        # (B, K, Nz)
    lvs = out["logvar_heads"]    # (B, K, Nz)
    B, K, Nz = mus.shape
    sq_flat = s_query.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
    mu_q = interp_1d_uniform(mus.reshape(B * K, Nz), sq_flat).reshape(B, K, -1)
    lv_q = interp_1d_uniform(lvs.reshape(B * K, Nz), sq_flat).reshape(B, K, -1).clamp(-6.0, 4.0)
    yq = y_query.unsqueeze(1)
    mk = mask.unsqueeze(1)
    var_q = torch.exp(lv_q)
    nll = 0.5 * (((yq - mu_q) ** 2) / var_q + lv_q)
    l_nll = (nll * mk).sum() / (mk.sum() * K).clamp_min(1.0)
    # DiverseNO repulsive diversity encourages spread across K heads without blowing up
    head_std = mus.std(dim=1).clamp_max(1.0).mean()
    return base + w_nll * l_nll - w_div * head_std


def compute_aphynity_loss(
    out: Dict[str, torch.Tensor],
    w_quad: torch.Tensor,
    s_query: torch.Tensor,
    y_query: torch.Tensor,
    mask: torch.Tensor,
    lambda_aug: float = 0.015,
    **kwargs,
) -> torch.Tensor:
    """APHYNITY minimal-norm discrepancy augmentation loss (Yin et al., ICLR 2021):
    Equal multi-task loss + scale-invariant L2 penalty on the neural augmentation F_a.
    """
    base = compute_coreno_loss(out, s_query, y_query, mask, **kwargs)
    aug = out["aug_delta"]
    u_scale = max(float(out.get("u_scale_val", 1.0)), 1e-3)
    w = w_quad.reshape(-1, w_quad.shape[-1]).to(dtype=aug.dtype)
    l_min_norm = (((aug / u_scale) ** 2) * w).sum(dim=-1).mean()
    return base + lambda_aug * l_min_norm
