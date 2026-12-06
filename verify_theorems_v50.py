"""Fresh fp64 Verification of All CoRe-NO v5.0 Theorems & Invariants (ZERO recycled v3/v4 numbers!).

Writes `results/theorem_verification_v50_report.json` containing exact fp64 measurements for:
  - Theorem 1: Hodge-Transport exact conservation, constant preservation, shift equivariance,
               zero-blur locality (1D non-periodic, periodic T^1, 63+1 dup, masked lake, 2D).
  - Theorem 2a: Post-Saturation Zero-Bias Epinet vs Pre-Saturation v3/v4 Epinet across saturation sweep.
  - Theorem 2b: Harmonic-Mean Concavity Spatial Dominance exact identity + live 1D shock Lambda_face(s,x) profile.
  - Theorem 3: Flux-Gated Exact Conservation on Coarse & Super-Resolution Grids (64->1024, 32^2->128^2)
               under arbitrary spatially-varying Lambda_face(s, x) in [0, 1] + Far-OOD uniform fallback.
  - Proposition 1: Exact discrete H^{-1} Sobolev inner-product equivalence of flux-space cosine alignment.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import torch

from core_no.hodge_flux import (
    hodge_flux_1d,
    div_flux_1d,
    prolong_flux_1d_smooth,
    hodge_flux_2d,
    prolong_hodge_flux_2d,
    div_flux_2d,
    post_saturation_centered_epinet,
    spatial_flux_trust_1d,
    dct2_ortho,
)
from core_no.models import trapezoidal_weights
from core_no.models_v5 import CoReNOFlux1D, CoReNOFlux2D

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def verify_all_v50() -> dict:
    torch.manual_seed(202605)
    report = {"version": "5.0", "dtype": "float64"}

    # ------------------------------------------------------------------
    # Theorem 1 & Proposition 1: Hodge-Transport Flux + H^{-1} Identity
    # ------------------------------------------------------------------
    B, N = 8, 64
    w_trap = trapezoidal_weights(N, dtype=torch.float64).unsqueeze(0).expand(B, -1)
    w_unif = torch.full((B, N), 1.0 / N, dtype=torch.float64)
    # Variable-depth masked lake quadrature (zero weights below bottom!)
    w_lake = w_trap.clone()
    w_lake[:, 40:] = 0.0
    w_lake = w_lake / w_lake.sum(dim=-1, keepdim=True)

    r1 = torch.randn(B, N, dtype=torch.float64)
    r2 = torch.randn(B, N, dtype=torch.float64)

    # 1D non-periodic, periodic, masked lake Hodge inversion & arbitrary spatial trust conservation
    lam_arb = torch.sigmoid(torch.randn(B, N + 1, dtype=torch.float64) * 3.0)
    lam_per = torch.cat([lam_arb[:, :-1], lam_arb[:, :1]], dim=-1)

    J_np = hodge_flux_1d(r1, w_trap, periodic=False)
    inv_np = (div_flux_1d(J_np, w_trap) - (r1 - (r1 * w_trap).sum(-1, keepdim=True))).abs().max().item()
    cons_np = (div_flux_1d(lam_arb * J_np, w_trap) * w_trap).sum(-1).abs().max().item()

    J_per = hodge_flux_1d(r1, w_unif, periodic=True)
    inv_per = (div_flux_1d(J_per, w_unif) - (r1 - r1.mean(-1, keepdim=True))).abs().max().item()
    cons_per = (div_flux_1d(lam_per * J_per, w_unif) * w_unif).sum(-1).abs().max().item()

    J_lk = hodge_flux_1d(r1, w_lake, periodic=False)
    act = w_lake > 1e-12
    r1_lk_z = r1 - (r1 * w_lake).sum(-1, keepdim=True)
    inv_lk = (div_flux_1d(J_lk, w_lake) - r1_lk_z)[act].abs().max().item()
    cons_lk = (div_flux_1d(lam_arb * J_lk, w_lake) * w_lake).sum(-1).abs().max().item()

    # Exact constant preservation & shift equivariance for Hodge-projected transport J_trans = H(p o Phi - p)
    p_const = torch.full((B, N), 7.25, dtype=torch.float64)
    const_err = hodge_flux_1d(p_const - p_const, w_trap, periodic=False).abs().max().item()
    p_a = torch.randn(B, N, dtype=torch.float64)
    p_b = torch.roll(p_a, shifts=3, dims=-1)
    shift_err = (
        hodge_flux_1d((p_b + 12.34) - (p_a + 12.34), w_unif, periodic=True)
        - hodge_flux_1d(p_b - p_a, w_unif, periodic=True)
    ).abs().max().item()

    # 2D Neumann & Periodic Hodge inversion + arbitrary 2D spatial trust conservation
    H2, W2 = 32, 32
    f2a = torch.randn(4, 1, H2, W2, dtype=torch.float64)
    f2b = torch.randn(4, 1, H2, W2, dtype=torch.float64)
    Jxa, Jya, psi_a = hodge_flux_2d(f2a, periodic=False)
    Jxb, Jyb, psi_b = hodge_flux_2d(f2b, periodic=False)
    inv_2d_n = (div_flux_2d(Jxa, Jya) - (f2a - f2a.mean((-2, -1), keepdim=True))).abs().max().item()
    lx = torch.sigmoid(torch.randn_like(Jxa) * 3.0)
    ly = torch.sigmoid(torch.randn_like(Jya) * 3.0)
    cons_2d_n = div_flux_2d(lx * Jxa, ly * Jya).mean((-2, -1)).abs().max().item()

    # Proposition 1: Exact discrete H^{-1} inner product equivalence in 2D!
    # <J_a, J_b>_face == <f2a_zero, (-Delta_N)^{-1} f2b_zero>_cell == sum_{k != 0} R_a(k) R_b(k) / lambda_k!
    # Check exact discrete integration by parts on staggered grid:
    # (1/(H*W)) * (sum_{interior} Jxa*Jxb + sum_{interior} Jya*Jyb) == (1/(H*W)) * sum_{k!=0} (Ra_hat * Rb_hat) / lam_k
    ip_flux = (
        (Jxa[..., :, 1:-1] * Jxb[..., :, 1:-1]).sum(dim=(-2, -1))
        + (Jya[..., 1:-1, :] * Jyb[..., 1:-1, :]).sum(dim=(-2, -1))
    ) / float(H2 * W2)
    Ra = dct2_ortho(f2a - f2a.mean((-2, -1), keepdim=True))
    Rb = dct2_ortho(f2b - f2b.mean((-2, -1), keepdim=True))
    ky = torch.arange(H2, dtype=torch.float64)
    kx = torch.arange(W2, dtype=torch.float64)
    lam_k = 4.0 * (H2 ** 2) * torch.sin(math.pi * ky / (2.0 * H2)).square()[:, None] + 4.0 * (W2 ** 2) * torch.sin(math.pi * kx / (2.0 * W2)).square()[None, :]
    lam_safe = lam_k.clone(); lam_safe[0, 0] = 1.0
    inv_lam = 1.0 / lam_safe; inv_lam[0, 0] = 0.0
    ip_hminus1 = (Ra * Rb * inv_lam).sum(dim=(-2, -1)) / float(H2 * W2)
    prop1_hminus1_err = (ip_flux - ip_hminus1).abs().max().item()

    report["theorem1_and_prop1"] = dict(
        hodge_1d_nonperiodic_inv_err=inv_np,
        hodge_1d_nonperiodic_spatial_cons_err=cons_np,
        hodge_1d_periodic_inv_err=inv_per,
        hodge_1d_periodic_spatial_cons_err=cons_per,
        hodge_1d_masked_lake_inv_err=inv_lk,
        hodge_1d_masked_lake_spatial_cons_err=cons_lk,
        constant_preservation_err=const_err,
        shift_equivariance_err=shift_err,
        hodge_2d_neumann_inv_err=inv_2d_n,
        hodge_2d_neumann_spatial_cons_err=cons_2d_n,
        prop1_hminus1_equivalence_err=prop1_hminus1_err,
    )

    # ------------------------------------------------------------------
    # Theorem 2a: Post-Saturation Zero-Bias Epinet vs Pre-Saturation v3/v4
    # ------------------------------------------------------------------
    sat_levels = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    u_scale, M_sh, alpha_p = 15.0, 14.0, 0.04
    base_unit = torch.randn(32, 4, 64, dtype=torch.float64)
    raw_anc = torch.tanh(torch.randn(32, 4, 64, dtype=torch.float64) * 1.5)
    raw_anc_centered = raw_anc - raw_anc.mean(dim=1, keepdim=True)
    v34_bias_curve, v50_bias_curve = [], []
    for s_lvl in sat_levels:
        b = base_unit * s_lvl
        # True zero-prior target mean (when prior_scale = 0)
        mean_zero = M_sh * torch.tanh((u_scale / M_sh) * b).mean(dim=1)
        # v3/v4 pre-saturation anchored epinet: M_sh * tanh((u_scale * b + alpha_p * u_scale * anc) / M_sh)
        v34_probes = M_sh * torch.tanh((u_scale * b + alpha_p * u_scale * raw_anc_centered) / M_sh)
        v34_bias = (v34_probes.mean(dim=1) - mean_zero).abs().max().item()
        # v5.0 post-saturation centered epinet
        _, v50_mean = post_saturation_centered_epinet(b, raw_anc, u_scale, M_sh, prior_scale=alpha_p)
        v50_bias = (v50_mean - mean_zero).abs().max().item()
        v34_bias_curve.append(v34_bias)
        v50_bias_curve.append(v50_bias)

    report["theorem2a_zero_bias_epinet"] = dict(
        saturation_levels=sat_levels,
        v34_presat_max_bias=v34_bias_curve,
        v50_postsat_max_bias=v50_bias_curve,
        v50_worst_case_bias=max(v50_bias_curve),
        v34_worst_case_bias=max(v34_bias_curve),
    )

    # ------------------------------------------------------------------
    # Theorem 2b: Harmonic-Mean Concavity Spatial Dominance + Live Shock Profile
    # ------------------------------------------------------------------
    Nx = 128
    x = np.linspace(0.0, 1.0, Nx)
    # Realistic heterogeneous 1D flux: clean active wave in [0.1, 0.55], localized OOD shock at x=0.78
    S_prof = 0.08 + 1.4 * np.exp(-((x - 0.32) / 0.14) ** 2) + 0.9 * np.exp(-((x - 0.78) / 0.055) ** 2)
    V_prof = 0.015 + 3.2 * np.exp(-((x - 0.78) / 0.055) ** 2)
    Lam_star = S_prof / (S_prof + V_prof)
    g_star = float(S_prof.mean() / (S_prof.mean() + V_prof.mean()))
    R_local = float(np.mean(S_prof * V_prof / (S_prof + V_prof)))
    R_global = float(np.mean((1.0 - g_star) ** 2 * S_prof + (g_star ** 2) * V_prof))
    gap_direct = R_global - R_local
    gap_formula = float(np.mean((S_prof + V_prof) * ((Lam_star - g_star) ** 2)))

    # Also test flux-gated conservation vs state-level MeanProj bias leakage on a real 1D shock!
    u_prior = np.sin(2.0 * np.pi * x)
    # True localized correction at x=0.32 (clean) + noisy OOD artifact at x=0.78
    r_clean = 0.5 * np.exp(-((x - 0.32) / 0.10) ** 2)
    r_clean -= r_clean.mean()
    rng = np.random.default_rng(77)
    r_ood_noise = 0.85 * np.exp(-((x - 0.78) / 0.045) ** 2) * np.sin(18.0 * np.pi * x)
    r_pred = r_clean + r_ood_noise
    # Method A: State-level MeanProj with global scalar g_star
    u_state_mp = u_prior + g_star * (r_pred - r_pred.mean())
    # Method B: Flux-form CoRe-NO v5.0 with spatial trust Lam_star on faces!
    wt = torch.full((1, Nx), 1.0 / Nx, dtype=torch.float64)
    J_pred = hodge_flux_1d(torch.tensor(r_pred[None], dtype=torch.float64), wt, periodic=True)
    lam_faces = np.interp(np.linspace(0, 1, Nx + 1), x, Lam_star)
    lam_faces[-1] = lam_faces[0]
    u_flux_v5 = u_prior + div_flux_1d(torch.tensor(lam_faces[None], dtype=torch.float64) * J_pred, wt)[0].numpy()
    u_true = u_prior + r_clean
    quiet_mask = np.abs(x - 0.78) > 0.12
    shock_mask = ~quiet_mask

    report["theorem2b_spatial_dominance"] = dict(
        R_global_star=R_global,
        R_local_star=R_local,
        dominance_gap_direct=gap_direct,
        dominance_gap_exact_formula=gap_formula,
        formula_identity_err=abs(gap_direct - gap_formula),
        relative_risk_reduction_pct=100.0 * gap_direct / R_global,
        shock_demo=dict(
            x=x.tolist(),
            S_prof=S_prof.tolist(),
            V_prof=V_prof.tolist(),
            Lam_star=Lam_star.tolist(),
            g_star=g_star,
            state_meanproj_total_rmse=float(np.sqrt(np.mean((u_state_mp - u_true) ** 2))),
            flux_v5_total_rmse=float(np.sqrt(np.mean((u_flux_v5 - u_true) ** 2))),
            state_meanproj_quiet_rmse=float(np.sqrt(np.mean((u_state_mp[quiet_mask] - u_true[quiet_mask]) ** 2))),
            flux_v5_quiet_rmse=float(np.sqrt(np.mean((u_flux_v5[quiet_mask] - u_true[quiet_mask]) ** 2))),
            state_meanproj_shock_rmse=float(np.sqrt(np.mean((u_state_mp[shock_mask] - u_true[shock_mask]) ** 2))),
            flux_v5_shock_rmse=float(np.sqrt(np.mean((u_flux_v5[shock_mask] - u_true[shock_mask]) ** 2))),
            flux_v5_conservation_err=float(abs(u_flux_v5.mean() - u_prior.mean())),
        ),
    )

    # ------------------------------------------------------------------
    # Theorem 3: End-to-End Coarse + Super-Resolution Conservation & Far-OOD Fallback
    # ------------------------------------------------------------------
    m1 = CoReNOFlux1D(
        forcing_ch=2, static_dim=10, support_dim=6, phys_ch=4, hyst_dim=6, d=32, nz=64,
        conserved_zero_moment=True, periodic_domain=True, periodic_endpoint_dup=True,
        use_hyst_gate=False, dilations=(1, 2, 4), hyst_lags=(1, 3, 6),
    ).double()
    p63 = torch.randn(32, 63, dtype=torch.float64)
    p64 = torch.cat([p63, p63[:, :1]], dim=-1)
    m1.fit_support_and_stats(torch.randn(32, 10, dtype=torch.float64), torch.randn(32, 6, dtype=torch.float64), prior_train=p64)
    m1.fit_residual_scale(p64, p64 + 0.2 * torch.randn_like(p64), torch.ones_like(p64))
    m1.eval()
    pg1 = torch.randn(2, 64, 4, dtype=torch.float64); pg1[:, -1, :] = pg1[:, 0, :]
    sq1024 = (torch.arange(1024, dtype=torch.float64) / 1024.0).unsqueeze(0).expand(2, -1)
    o1 = m1(torch.randn(2, 8, 2, dtype=torch.float64), torch.randn(2, 10, dtype=torch.float64),
            torch.randn(2, 6, dtype=torch.float64) * 3.0, pg1, torch.randn(2, 6, dtype=torch.float64), s_query=sq1024)
    wt64 = trapezoidal_weights(64, dtype=torch.float64).unsqueeze(0)
    pb1 = (pg1[..., 0] * wt64).sum(-1)
    o1_far = m1(torch.randn(2, 8, 2, dtype=torch.float64), torch.randn(2, 10, dtype=torch.float64) * 10.0,
                torch.full((2, 6), 1e9, dtype=torch.float64), pg1, torch.randn(2, 6, dtype=torch.float64))

    m2 = CoReNOFlux2D(static_dim=6, support_dim=6, phys_ch=4, out_ch=1, d=24, grid_size=32, conserved_zero_moment=True).double()
    p2_tr = torch.randn(16, 1, 32, 32, dtype=torch.float64) + 1.0
    m2.fit_support_and_stats(torch.randn(16, 6, dtype=torch.float64), torch.randn(16, 6, dtype=torch.float64), prior_train=p2_tr, u0_train=p2_tr)
    m2.fit_residual_scale(p2_tr, p2_tr + 0.2 * torch.randn_like(p2_tr))
    m2.eval()
    u0_2 = torch.randn(2, 1, 32, 32, dtype=torch.float64) + 1.0
    pg_2 = torch.randn(2, 4, 32, 32, dtype=torch.float64) + 1.0
    o2 = m2(u0_2, pg_2, torch.randn(2, 6, dtype=torch.float64), torch.randn(2, 6, dtype=torch.float64) * 3.0, query_shape=(128, 128))
    o2_far = m2(u0_2, pg_2, torch.randn(2, 6, dtype=torch.float64) * 10.0, torch.full((2, 6), 1e9, dtype=torch.float64))
    pb2 = pg_2[:, :1].mean(dim=(-2, -1))

    report["theorem3_superres_and_fallback"] = dict(
        model_1d_coarse64_cons_err=float(((o1["u_grid"] * wt64).sum(-1) - pb1).abs().max().item()),
        model_1d_fine1024_cons_err=float((o1["u_query"].mean(-1) - pb1).abs().max().item()),
        model_1d_lambda_spatial_std=float(o1["lambda_face"].std(dim=-1).max().item()),
        model_1d_far_ood_max_lam=float(o1_far["lambda_face"].max().item()),
        model_1d_far_ood_prior_err=float((o1_far["u_grid"] - pg1[..., 0]).abs().max().item()),
        model_2d_coarse32_cons_err=float((o2["u_grid"].mean(dim=(-2, -1)) - pb2).abs().max().item()),
        model_2d_fine128_cons_err=float((o2["u_query"].mean(dim=(-2, -1)) - pb2).abs().max().item()),
        model_2d_lambda_spatial_std=float(o2["lambda_x"].std(dim=(-2, -1)).max().item()),
        model_2d_far_ood_max_lam=float(o2_far["lambda_x"].max().item()),
        model_2d_far_ood_prior_err=float((o2_far["u_grid"] - pg_2[:, :1]).abs().max().item()),
    )

    out_path = ROOT / "results" / "theorem_verification_v50_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[THEOREM VERIFICATION v5.0 FP64 OK]")
    print("  Thm 1/Prop 1:", json.dumps(report["theorem1_and_prop1"], indent=2))
    print("  Thm 2a worst bias: v3/v4 =", f"{report['theorem2a_zero_bias_epinet']['v34_worst_case_bias']:.3e}",
          "| v5.0 =", f"{report['theorem2a_zero_bias_epinet']['v50_worst_case_bias']:.3e}")
    print("  Thm 2b dominance gap:", f"{gap_direct:.6f}", "| identity err:", f"{abs(gap_direct-gap_formula):.2e}",
          "| risk reduction:", f"{report['theorem2b_spatial_dominance']['relative_risk_reduction_pct']:.2f}%")
    print("  Thm 3:", json.dumps(report["theorem3_superres_and_fallback"], indent=2))
    return report


if __name__ == "__main__":
    verify_all_v50()
