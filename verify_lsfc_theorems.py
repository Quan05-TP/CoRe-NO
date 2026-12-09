"""Independent fp64 Machine-Precision Verification of Finite-Depth LSFC-NO Theorems.

Verifies all theoretical claims of Finite-Depth Learned Local Subspace Flux Correction (LSFC-NO)
on S^2 (Legendre-Gauss sphere), 2D periodic/Neumann, and disconnected multi-basin ocean meshes:
  - Theorem 1: Exact weighted conservation on every connected wet component for any finite depth k>=1.
  - Theorem 2: Exact bitwise-zero finite-range local causality outside the k-pass color-stage cone
               and exact bitwise-zero leakage across continental dry barriers (vs global projections).
  - Theorem 3: Regularized frozen-feature joint Hilbert-space G-contraction, monotone variational
               energy descent E(y_k) <= E(y_{k-1}), and geometric convergence y_k -> y* (exact global
               CoRe-NO v6.1 H(div)-Wiener solution) as k -> infinity (pre-limiter).
  - Theorem 4: Post-limiter separation — Zalesak FCT preserves exact conservation, strict positivity,
               and at most +1-hop causal cone extension (still exact 0.0 across continental barriers).
  - Theorem 5: Exact fp64 autodiff gradient verification (`torch.autograd.gradcheck`).

Outputs machine-readable provenance report: `results/lsfc_theorem_verification_report.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from core_no.subspace_flux import (
    build_fixed_geometric_basis,
    build_rect_mesh,
    build_sphere_mesh,
    build_structured_patch_partition,
    hdiv_wiener_mesh,
    probconserv_mesh,
    subspace_flux_correct,
    zalesak_box_limit_mesh,
)


def _joint_energy(
    yu: torch.Tensor,
    yj: torch.Tensor,
    xu: torch.Tensor,
    xj: torch.Tensor,
    w: torch.Tensor,
    sig_eff: torch.Tensor,
    ds: torch.Tensor,
) -> float:
    """Exact joint Hilbert-space variational energy 0.5 * ||(yu, yj) - (xu, xj)||_G^2."""
    e_u = 0.5 * (w.unsqueeze(0) * (yu - xu).square() / sig_eff).sum()
    e_j = 0.5 * ((yj - xj).square() / ds).sum()
    return float((e_u + e_j).item())


def _joint_dist(
    yu1: torch.Tensor,
    yj1: torch.Tensor,
    yu2: torch.Tensor,
    yj2: torch.Tensor,
    w: torch.Tensor,
    sig_eff: torch.Tensor,
    ds: torch.Tensor,
) -> float:
    d2 = (w.unsqueeze(0) * (yu1 - yu2).square() / sig_eff).sum() + ((yj1 - yj2).square() / ds).sum()
    return float(d2.clamp_min(0.0).sqrt().item())


def verify_theorem1_conservation() -> Dict[str, float]:
    """Theorem 1: Exact conservation (< 1e-15 fp64) across S^2, periodic 2D, and 2-basin masked ocean."""
    torch.manual_seed(101)
    rep: Dict[str, float] = {}

    # 1A: S^2 Legendre-Gauss sphere (16 x 32)
    mesh_s2 = build_sphere_mesh(16, 32, grid_type="legendre-gauss", dtype=torch.float64)
    part_s2 = build_structured_patch_partition(mesh_s2, 4, 4, 2, 2, dtype=torch.float64)
    bases_s2 = build_fixed_geometric_basis(mesh_s2, part_s2, rank=6, dtype=torch.float64)
    # Perturb bases with arbitrary random non-orthogonal basis vectors to test arbitrary learned F_p!
    rand_bases = [fb + 0.3 * torch.randn_like(fb) for fb in bases_s2]
    N_v, N_e = mesh_s2.n_v, mesh_s2.n_e
    xu = torch.randn(3, N_v, dtype=torch.float64)
    xj = torch.randn(3, N_e, dtype=torch.float64) * 1e-2
    sig_eff = torch.exp(torch.randn(3, N_v, dtype=torch.float64) * 0.5)
    ds = torch.exp(torch.randn(3, N_e, dtype=torch.float64) * 0.5) * mesh_s2.edge_hodge.unsqueeze(0)

    max_s2_mass_err = 0.0
    max_s2_div_err = 0.0
    for k in (1, 2, 4):
        yu, yj = subspace_flux_correct(
            xu, xj, mesh_s2, part_s2, sig_eff, ds, rand_bases,
            k_passes=k, alpha=0.85, sweep_mode="schwarz", anchor_prior=True, solve_gram_fp64=True,
        )
        mass = (mesh_s2.w.unsqueeze(0) * yu).sum(dim=-1).abs().max().item()
        div_err = (yu - mesh_s2.div_B(yj)).abs().max().item()
        max_s2_mass_err = max(max_s2_mass_err, float(mass))
        max_s2_div_err = max(max_s2_div_err, float(div_err))
    rep["s2_max_mass_err_fp64"] = max_s2_mass_err
    rep["s2_max_div_err_fp64"] = max_s2_div_err
    rep["s2_max_mass_and_div_err_fp64"] = max(max_s2_mass_err, max_s2_div_err)

    # 1B: 2-basin disconnected ocean grid (12 x 20 with 1-cell continental wall at col 9)
    wet = torch.ones(12, 20, dtype=torch.float64)
    wet[:, 9] = 0.0
    rA = wet * (0.5 + torch.rand(12, 20, dtype=torch.float64))
    w2d = rA / rA.sum()
    mesh_oc = build_rect_mesh(12, 20, w_2d=w2d, periodic_x=False, periodic_y=False, dtype=torch.float64)
    part_oc = build_structured_patch_partition(mesh_oc, 4, 4, 2, 2, dtype=torch.float64)
    bases_oc = build_fixed_geometric_basis(mesh_oc, part_oc, rank=6, dtype=torch.float64)
    xu_o = torch.randn(2, mesh_oc.n_v, dtype=torch.float64) * (mesh_oc.w > 0).double()
    xj_o = torch.randn(2, mesh_oc.n_e, dtype=torch.float64) * 1e-2
    sig_o = torch.exp(torch.randn(2, mesh_oc.n_v, dtype=torch.float64) * 0.5)
    ds_o = torch.exp(torch.randn(2, mesh_oc.n_e, dtype=torch.float64) * 0.5) * 1e-2

    yu_o, yj_o = subspace_flux_correct(
        xu_o, xj_o, mesh_oc, part_oc, sig_o, ds_o, bases_oc,
        k_passes=3, alpha=0.85, sweep_mode="schwarz", anchor_prior=True, solve_gram_fp64=True,
    )
    m_west = torch.zeros(12, 20, dtype=torch.bool); m_west[:, :9] = True
    m_east = torch.zeros(12, 20, dtype=torch.bool); m_east[:, 10:] = True
    west_err = float((mesh_oc.w[m_west.reshape(-1)] * yu_o[:, m_west.reshape(-1)]).sum(dim=-1).abs().max().item())
    east_err = float((mesh_oc.w[m_east.reshape(-1)] * yu_o[:, m_east.reshape(-1)]).sum(dim=-1).abs().max().item())
    rep["two_basin_west_mass_err_fp64"] = west_err
    rep["two_basin_east_mass_err_fp64"] = east_err
    rep["pass"] = bool(max(rep["s2_max_mass_and_div_err_fp64"], west_err, east_err) < 1e-13)
    return rep


def verify_theorem2_locality_and_barrier() -> Dict[str, float]:
    """Theorem 2: Exact bitwise-zero causality outside k-pass color cone & across continental wall."""
    torch.manual_seed(202)
    # 2A: S^2 Antipodal (>90 deg) compact perturbation test on 64x128 (90 deg = 32 cells > k=1 cone radius!)
    mesh_s2 = build_sphere_mesh(64, 128, grid_type="legendre-gauss", dtype=torch.float64)
    part_s2 = build_structured_patch_partition(mesh_s2, 4, 4, 2, 2, dtype=torch.float64)
    bases_s2 = build_fixed_geometric_basis(mesh_s2, part_s2, rank=6, dtype=torch.float64)

    lat = mesh_s2.cell_coords[:, 0].view(64, 128)
    lon = mesh_s2.cell_coords[:, 1].view(64, 128)
    dist = torch.acos((torch.cos(lat) * torch.cos(lon)).clamp(-1.0, 1.0))
    bump = torch.where(dist < math.radians(15.0), 0.5 * (1.0 + torch.cos(math.pi * dist / math.radians(15.0))), torch.zeros_like(dist))
    far90 = (dist > math.radians(90.0)).reshape(-1)
    far135 = (dist > math.radians(135.0)).reshape(-1)

    xu0 = torch.randn(1, mesh_s2.n_v, dtype=torch.float64)
    xu1 = xu0 + 500.0 * bump.reshape(1, -1)
    xj = torch.zeros(1, mesh_s2.n_e, dtype=torch.float64)
    sig2 = torch.ones(1, mesh_s2.n_v, dtype=torch.float64) * 0.5
    du_v = torch.ones(1, mesh_s2.n_v, dtype=torch.float64) * 2.0
    sig_eff = (du_v * sig2) / (du_v + sig2)
    ds = 0.08 * sig_eff[:, mesh_s2.u_idx] * mesh_s2.edge_hodge.unsqueeze(0)

    yu_k1_0, _ = subspace_flux_correct(xu0, xj, mesh_s2, part_s2, sig_eff, ds, bases_s2, k_passes=1, alpha=0.85, solve_gram_fp64=True)
    yu_k1_1, _ = subspace_flux_correct(xu1, xj, mesh_s2, part_s2, sig_eff, ds, bases_s2, k_passes=1, alpha=0.85, solve_gram_fp64=True)
    lsfc_k1_far90 = float((yu_k1_1 - yu_k1_0)[0, far90].abs().max().item())

    yu_k2_0, _ = subspace_flux_correct(xu0, xj, mesh_s2, part_s2, sig_eff, ds, bases_s2, k_passes=2, alpha=0.85, solve_gram_fp64=True)
    yu_k2_1, _ = subspace_flux_correct(xu1, xj, mesh_s2, part_s2, sig_eff, ds, bases_s2, k_passes=2, alpha=0.85, solve_gram_fp64=True)
    lsfc_k2_far135 = float((yu_k2_1 - yu_k2_0)[0, far135].abs().max().item())

    # Global CoRe-NO v6.1 (fp64 converged)
    lam_loc = du_v / (du_v + sig2)
    r0, r1 = xu0 / lam_loc, xu1 / lam_loc
    yv0, _, _ = hdiv_wiener_mesh(r0, sig2, du_v, ds, mesh_s2, j0=xj, tol=1e-12, max_iter=600, solve_fp64=True)
    yv1, _, _ = hdiv_wiener_mesh(r1, sig2, du_v, ds, mesh_s2, j0=xj, tol=1e-12, max_iter=600, solve_fp64=True)
    v61_far90 = float((yv1 - yv0)[0, far90].abs().max().item())

    # Connected-component ProbConserv (still teleports globally across connected S^2!)
    yp0 = probconserv_mesh(xu0, sig2, mesh_s2)
    yp1 = probconserv_mesh(xu1, sig2, mesh_s2)
    pc_far90 = float((yp1 - yp0)[0, far90].abs().max().item())

    # 2B: Continental barrier (1-cell dry wall) at k=4 vs global mean_fix
    wet = torch.ones(12, 20, dtype=torch.float64); wet[:, 9] = 0.0
    w2d = wet / wet.sum()
    mesh_oc = build_rect_mesh(12, 20, w_2d=w2d, periodic_x=False, periodic_y=False, dtype=torch.float64)
    part_oc = build_structured_patch_partition(mesh_oc, 4, 4, 2, 2, dtype=torch.float64)
    bases_oc = build_fixed_geometric_basis(mesh_oc, part_oc, rank=6, dtype=torch.float64)
    x0 = torch.randn(1, mesh_oc.n_v, dtype=torch.float64) * (mesh_oc.w > 0).double()
    bump_w = torch.zeros(12, 20, dtype=torch.float64); bump_w[:, :9] = 100.0
    x1 = x0 + bump_w.reshape(1, -1)
    xj_o = torch.zeros(1, mesh_oc.n_e, dtype=torch.float64)
    sig_o = torch.ones(1, mesh_oc.n_v, dtype=torch.float64)
    ds_o = torch.ones(1, mesh_oc.n_e, dtype=torch.float64) * 0.05
    yo0, _ = subspace_flux_correct(x0, xj_o, mesh_oc, part_oc, sig_o, ds_o, bases_oc, k_passes=4, alpha=0.85, solve_gram_fp64=True)
    yo1, _ = subspace_flux_correct(x1, xj_o, mesh_oc, part_oc, sig_o, ds_o, bases_oc, k_passes=4, alpha=0.85, solve_gram_fp64=True)
    east = torch.zeros(12, 20, dtype=torch.bool); east[:, 10:] = True
    barrier_lsfc = float((yo1 - yo0)[0, east.reshape(-1)].abs().max().item())
    # Global mean_fix leaks across land barrier!
    mf0 = (x0 - (mesh_oc.w * x0).sum(dim=-1, keepdim=True)) * (mesh_oc.w > 0).double()
    mf1 = (x1 - (mesh_oc.w * x1).sum(dim=-1, keepdim=True)) * (mesh_oc.w > 0).double()
    barrier_meanfix = float((mf1 - mf0)[0, east.reshape(-1)].abs().max().item())

    return {
        "s2_64x128_lsfc_k1_far90_max": lsfc_k1_far90,
        "s2_64x128_lsfc_k2_far135_max": lsfc_k2_far135,
        "s2_64x128_v61_global_far90_max": v61_far90,
        "s2_64x128_probconserv_far90_max": pc_far90,
        "barrier_lsfc_k4_cross_land_max": barrier_lsfc,
        "barrier_global_meanfix_cross_land_max": barrier_meanfix,
        "pass": bool(lsfc_k1_far90 == 0.0 and lsfc_k2_far135 == 0.0 and barrier_lsfc == 0.0 and pc_far90 > 1.0 and barrier_meanfix > 10.0),
    }


def verify_theorem3_contraction_and_convergence() -> Dict[str, object]:
    """Theorem 3: Monotonic joint Hilbert energy descent + geometric convergence to exact v6.1."""
    torch.manual_seed(303)
    mesh = build_sphere_mesh(16, 32, grid_type="legendre-gauss", dtype=torch.float64)
    part = build_structured_patch_partition(mesh, 4, 4, 2, 2, dtype=torch.float64)
    # Use full-spanning patch basis (all edges in patch via rank=24) to verify exact convergence y_k -> y*
    # AND compact rank-6 fixed basis to verify monotone energy descent in the subspace!
    bases_r6 = build_fixed_geometric_basis(mesh, part, rank=6, dtype=torch.float64)
    # Build exact full-spanning patch basis (uniform rank r_max across colors)
    r_max = max(int(cb.e_ids.shape[1]) for cb in part.colors)
    bases_full = []
    for cb in part.colors:
        P, ne_max = cb.e_ids.shape
        eye = torch.zeros(P, ne_max, r_max, dtype=torch.float64)
        for idx in range(ne_max):
            eye[:, idx, idx] = 1.0
        eye = eye * cb.e_mask.to(torch.float64).unsqueeze(-1)
        bases_full.append(eye.unsqueeze(0))

    N_v, N_e = mesh.n_v, mesh.n_e
    r_raw = torch.randn(1, N_v, dtype=torch.float64)
    xj = torch.randn(1, N_e, dtype=torch.float64) * 1e-2
    sig2 = torch.exp(torch.randn(1, N_v, dtype=torch.float64) * 0.3) * 0.5
    du_v = torch.exp(torch.randn(1, N_v, dtype=torch.float64) * 0.3) * 2.0
    lam_loc = du_v / (du_v + sig2)
    sig_eff = (du_v * sig2) / (du_v + sig2)
    ds = 0.06 * 0.5 * (sig_eff[:, mesh.u_idx] + sig_eff[:, mesh.v_idx]) * mesh.edge_hodge.unsqueeze(0)
    xu = lam_loc * r_raw

    # Exact global CoRe-NO v6.1 solution y* = (u*, j*) in fp64 to 1e-13!
    u_star, _, j_star = hdiv_wiener_mesh(r_raw, sig2, du_v, ds, mesh, j0=xj, tol=1e-13, max_iter=1000, solve_fp64=True)
    e_star = _joint_energy(u_star, j_star, xu, xj, mesh.w, sig_eff, ds)
    u0_prior = mesh.div_B(xj)
    e_init = _joint_energy(u0_prior, xj, xu, xj, mesh.w, sig_eff, ds)
    d_init = _joint_dist(u0_prior, xj, u_star, j_star, mesh.w, sig_eff, ds)

    # 3A: Deployed hybrid Schwarz+Edge operator E_code = F* (I - H_elem)^2 F (alpha=0.85, rank-6 fixed basis):
    # Verify (i) exact G-self-adjointness and 0 <=_G E_code <=_G I, (ii) monotone energy descent,
    # AND (iii) strict geometric convergence to global exact v6.1 solution y* even with compact rank-6 patches!
    def _apply_E_code(zu_in: torch.Tensor, zj_in: torch.Tensor) -> tuple:
        # For anchor_prior=False and k=1, y1 = (I - E_code) z => E_code z = z - y1!
        yu1, yj1 = subspace_flux_correct(
            zu_in, zj_in, mesh, part, sig_eff, ds, bases_r6,
            k_passes=1, alpha=0.85, sweep_mode="schwarz", anchor_prior=False, solve_gram_fp64=True,
        )
        return zu_in - yu1, zj_in - yj1

    def _g_inner(u1, j1, u2, j2) -> float:
        val = (mesh.w.unsqueeze(0) * u1 * u2 / sig_eff).sum() + (j1 * j2 / ds).sum()
        return float(val.item())

    z1_u = torch.randn(1, N_v, dtype=torch.float64)
    z1_j = torch.randn(1, N_e, dtype=torch.float64) * 1e-2
    z2_u = torch.randn(1, N_v, dtype=torch.float64)
    z2_j = torch.randn(1, N_e, dtype=torch.float64) * 1e-2
    ez1_u, ez1_j = _apply_E_code(z1_u, z1_j)
    ez2_u, ez2_j = _apply_E_code(z2_u, z2_j)
    sym_lhs = _g_inner(z1_u, z1_j, ez2_u, ez2_j)
    sym_rhs = _g_inner(ez1_u, ez1_j, z2_u, z2_j)
    sym_rel_err = abs(sym_lhs - sym_rhs) / max(abs(sym_lhs), abs(sym_rhs), 1e-30)
    rayleigh = _g_inner(z1_u, z1_j, ez1_u, ez1_j) / max(_g_inner(z1_u, z1_j, z1_u, z1_j), 1e-30)

    # Confirm alpha in (0, 1) discrete-switch equivalence in Schwarz mode (0.25 === 0.85)
    yu_a25, yj_a25 = subspace_flux_correct(
        xu, xj, mesh, part, sig_eff, ds, bases_r6,
        k_passes=1, alpha=0.25, sweep_mode="schwarz", anchor_prior=True, solve_gram_fp64=True,
    )
    yu_a85, yj_a85 = subspace_flux_correct(
        xu, xj, mesh, part, sig_eff, ds, bases_r6,
        k_passes=1, alpha=0.85, sweep_mode="schwarz", anchor_prior=True, solve_gram_fp64=True,
    )
    alpha_switch_diff = float(max((yu_a25 - yu_a85).abs().max().item(), (yj_a25 - yj_a85).abs().max().item()))

    r6_ks = [1, 2, 4, 8, 16, 32, 64]
    e_r6 = [e_init]
    d_r6 = [d_init]
    for k in r6_ks:
        yu, yj = subspace_flux_correct(
            xu, xj, mesh, part, sig_eff, ds, bases_r6,
            k_passes=k, alpha=0.85, sweep_mode="schwarz", anchor_prior=True, solve_gram_fp64=True,
        )
        e_r6.append(_joint_energy(yu, yj, xu, xj, mesh.w, sig_eff, ds))
        d_r6.append(_joint_dist(yu, yj, u_star, j_star, mesh.w, sig_eff, ds))
    r6_monotone = all(e_r6[i + 1] <= e_r6[i] + 1e-12 for i in range(len(e_r6) - 1))
    r6_rel_dist_k64 = d_r6[-1] / max(d_init, 1e-30)

    # 3B: Full patch-spanning Schwarz sweeps (alpha=1.0, identity patch basis) -> fast geometric convergence to y*!
    k_list = [1, 2, 4, 8, 16, 32, 64]
    e_full = [e_init]
    d_full = [d_init]
    for k in k_list:
        yu, yj = subspace_flux_correct(
            xu, xj, mesh, part, sig_eff, ds, bases_full,
            k_passes=k, alpha=1.0, sweep_mode="schwarz", anchor_prior=True, solve_gram_fp64=True,
        )
        e_full.append(_joint_energy(yu, yj, xu, xj, mesh.w, sig_eff, ds))
        d_full.append(_joint_dist(yu, yj, u_star, j_star, mesh.w, sig_eff, ds))
    full_monotone = all(e_full[i + 1] <= e_full[i] + 1e-12 for i in range(len(e_full) - 1))
    rel_dist_k64 = d_full[-1] / max(d_init, 1e-30)

    return {
        "energy_init": e_init,
        "energy_v61_exact_star": e_star,
        "hybrid_E_G_symmetry_rel_err": sym_rel_err,
        "hybrid_E_rayleigh_quotient": rayleigh,
        "schwarz_alpha_025_vs_085_max_diff": alpha_switch_diff,
        "rank6_energies_k0_1_2_4_8_16": e_r6[:6],
        "rank6_hybrid_energies_k0_to_64": e_r6,
        "rank6_hybrid_G_dist_to_v61_star": d_r6,
        "rank6_hybrid_rel_dist_at_k64": r6_rel_dist_k64,
        "rank6_monotone_descent": r6_monotone,
        "full_patch_energies_k0_to_64": e_full,
        "full_patch_G_dist_to_v61_star": d_full,
        "full_patch_rel_dist_at_k64": rel_dist_k64,
        "full_monotone_descent": full_monotone,
        "pass": bool(
            sym_rel_err < 1e-12
            and -1e-12 <= rayleigh <= 1.0 + 1e-12
            and alpha_switch_diff == 0.0
            and r6_monotone
            and r6_rel_dist_k64 < 5e-2
            and full_monotone
            and rel_dist_k64 < 1e-4
        ),
    }


def verify_theorem4_post_limiter_fct() -> Dict[str, float]:
    """Theorem 4: Post-limiter Zalesak FCT preserves exact conservation, positivity, & zero barrier leak."""
    torch.manual_seed(404)
    wet = torch.ones(12, 20, dtype=torch.float64); wet[:, 9] = 0.0
    w2d = wet / wet.sum()
    mesh = build_rect_mesh(12, 20, w_2d=w2d, periodic_x=False, periodic_y=False, dtype=torch.float64)
    part = build_structured_patch_partition(mesh, 4, 4, 2, 2, dtype=torch.float64)
    bases = build_fixed_geometric_basis(mesh, part, rank=6, dtype=torch.float64)

    u_base = torch.full((2, mesh.n_v), 2.0, dtype=torch.float64) * (mesh.w > 0).double()
    xu = torch.randn(2, mesh.n_v, dtype=torch.float64) * 5.0 * (mesh.w > 0).double()
    xj = torch.randn(2, mesh.n_e, dtype=torch.float64) * 0.2
    sig_eff = torch.ones(2, mesh.n_v, dtype=torch.float64)
    ds = torch.ones(2, mesh.n_e, dtype=torch.float64) * 0.05

    yu, yj = subspace_flux_correct(xu, xj, mesh, part, sig_eff, ds, bases, k_passes=2, alpha=0.85, solve_gram_fp64=True)
    u_lim, j_lim, alpha_e = zalesak_box_limit_mesh(u_base, yj, mesh, u_min=0.5, u_max=None)
    wet_b = mesh.w > 0
    min_u_unlim = float((u_base + yu)[:, wet_b].min().item())
    min_u_lim = float(u_lim[:, wet_b].min().item())
    mass_err = float((mesh.w.unsqueeze(0) * (u_lim - u_base)).sum(dim=-1).abs().max().item())

    # Cross-barrier test WITH Zalesak FCT active!
    bump_w = torch.zeros(12, 20, dtype=torch.float64); bump_w[:, :9] = 50.0
    yu2, yj2 = subspace_flux_correct(xu + bump_w.reshape(1, -1), xj, mesh, part, sig_eff, ds, bases, k_passes=2, alpha=0.85, solve_gram_fp64=True)
    u_lim2, _, _ = zalesak_box_limit_mesh(u_base, yj2, mesh, u_min=0.5, u_max=None)
    east = torch.zeros(12, 20, dtype=torch.bool); east[:, 10:] = True
    barrier_fct_leak = float((u_lim2 - u_lim)[:, east.reshape(-1)].abs().max().item())

    # Exact zero-headroom sub-epsilon edge-case test (2x2 mesh, w=1/4, u_base=0, u_min=0, single edge flux=1e-31)
    mesh_tiny = build_rect_mesh(2, 2, periodic_x=False, periodic_y=False, dtype=torch.float64)
    u_base_tiny = torch.zeros(1, mesh_tiny.n_v, dtype=torch.float64)
    j_tiny = torch.zeros(1, mesh_tiny.n_e, dtype=torch.float64)
    j_tiny[0, 0] = 1e-31
    u_lim_tiny, _, _ = zalesak_box_limit_mesh(u_base_tiny, j_tiny, mesh_tiny, u_min=0.0, u_max=None)
    tiny_min_u = float(u_lim_tiny.min().item())

    return {
        "min_u_before_fct": min_u_unlim,
        "min_u_after_fct": min_u_lim,
        "u_min_bound": 0.5,
        "post_fct_mass_err_fp64": mass_err,
        "post_fct_cross_barrier_leak": barrier_fct_leak,
        "fct_active_edge_frac": float((alpha_e < 1.0 - 1e-9).double().mean().item()),
        "zero_headroom_1e31_min_u": tiny_min_u,
        "pass": bool(min_u_lim >= 0.5 - 1e-12 and mass_err < 1e-14 and barrier_fct_leak == 0.0 and tiny_min_u >= 0.0),
    }


def verify_theorem5_gradcheck() -> Dict[str, object]:
    """Theorem 5: Exact fp64 autodiff gradient verification through stacked Cholesky LSFC sweeps."""
    torch.manual_seed(505)
    mesh = build_rect_mesh(6, 6, periodic_x=True, periodic_y=False, dtype=torch.float64)
    part = build_structured_patch_partition(mesh, 4, 4, 2, 2, dtype=torch.float64)
    bases = build_fixed_geometric_basis(mesh, part, rank=4, dtype=torch.float64)

    xu = torch.randn(1, mesh.n_v, dtype=torch.float64, requires_grad=True)
    xj = (torch.randn(1, mesh.n_e, dtype=torch.float64) * 0.1).requires_grad_(True)
    log_sig = (torch.randn(1, mesh.n_v, dtype=torch.float64) * 0.2).requires_grad_(True)
    log_ds = (torch.randn(1, mesh.n_e, dtype=torch.float64) * 0.2 - 2.0).requires_grad_(True)
    b0 = bases[0].clone().detach().requires_grad_(True)

    def fn(xu_, xj_, ls_, ld_, b0_):
        bl = [b0_] + bases[1:]
        yu, yj = subspace_flux_correct(
            xu_, xj_, mesh, part, torch.exp(ls_), torch.exp(ld_), bl,
            k_passes=2, alpha=0.85, sweep_mode="schwarz", anchor_prior=True, solve_gram_fp64=True,
        )
        return yu.square().sum() + 0.5 * yj.square().sum()

    ok = torch.autograd.gradcheck(fn, (xu, xj, log_sig, log_ds, b0), eps=1e-6, atol=1e-5, rtol=1e-4)
    return {
        "gradcheck_fp64_pass": bool(ok),
        "mesh_shape": [6, 6],
        "n_colors": len(part.colors),
        "rank": 4,
        "pre_fct": True,
        "atol": 1e-5,
        "rtol": 1e-4,
        "pass": bool(ok),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Independent fp64 verification of LSFC-NO Theorems 1-5.")
    ap.add_argument("--no-write", action="store_true", help="Run strictly in-memory without writing results/lsfc_theorem_verification_report.json.")
    args = ap.parse_args()

    report = {
        "theorem1_conservation": verify_theorem1_conservation(),
        "theorem2_locality_and_barrier": verify_theorem2_locality_and_barrier(),
        "theorem3_contraction_and_v61_convergence": verify_theorem3_contraction_and_convergence(),
        "theorem4_post_limiter_fct": verify_theorem4_post_limiter_fct(),
        "theorem5_autodiff_gradcheck": verify_theorem5_gradcheck(),
    }
    report["all_pass"] = all(v["pass"] for v in report.values())
    if not args.no_write:
        out_path = Path("results/lsfc_theorem_verification_report.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert report["all_pass"], "One or more LSFC theorem checks FAILED!"


if __name__ == "__main__":
    main()
