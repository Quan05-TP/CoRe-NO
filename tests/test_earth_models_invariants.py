"""Invariant & Symmetry Tests for Earth-System Models (ecco_natl.py + models_earth.py helpers).

Verifies on realistic masked regional ocean geometry (with coastline, island, and interior section):
  1. Exact regional weighted mass/heat conservation across all 6 conservative modes (mean_fix,
     probconserv, direct_fv_fct, v61_hdiv, lsfc_fixed, lsfc_learned).
  2. Exact interior-section cut balance: for the northern subdomain above the preregistered
     interior section, sum_{i in North} w_i (H_{t+1} - H_base)_i === signed section heat flux!
  3. Exact face-reorientation invariance (S = diag(+-1)) on MultiChannelCovariantFluxHead and
     MultiChannelCovariantPatchBasis!
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from core_no.baselines_earth import MeshFluxGNN, SphericalTransolver
from core_no.models_earth import MultiChannelCovariantFluxHead, MultiChannelCovariantPatchBasis, SharedCovariantFluxAndBasis
from core_no.subspace_flux import (
    build_fixed_geometric_basis,
    build_sphere_mesh,
    build_structured_patch_partition,
    subspace_flux_correct,
)
from earth_bench.ecco_natl import RegionalOceanHeatModel, build_natl_ecco_mesh


def test_multichannel_covariant_flux_and_patch_basis_exact_face_flip():
    """Verify arbitrary face flips S = diag(+-1) give J' = S J and B' J_k' === B J_k (< 1e-13)!"""
    torch.manual_seed(77)
    H, W = 8, 12
    mesh = build_sphere_mesh(H, W, grid_type="legendre-gauss", dtype=torch.float64)
    signs = (torch.randint(0, 2, (mesh.n_e,)) * 2 - 1).to(torch.float64)
    mesh_f = mesh.flip_edges(signs)

    part = build_structured_patch_partition(mesh, patch_h=4, patch_w=4, stride_h=2, stride_w=2, dtype=torch.float64)
    part_f = build_structured_patch_partition(mesh_f, patch_h=4, patch_w=4, stride_h=2, stride_w=2, dtype=torch.float64)
    fb = build_fixed_geometric_basis(mesh, part, rank=6, dtype=torch.float64)
    fb_f = build_fixed_geometric_basis(mesh_f, part_f, rank=6, dtype=torch.float64)

    flux_head = MultiChannelCovariantFluxHead(feat_dim=12, out_ch=3, hidden_dim=24, n_cov=3).double()
    basis_gen = MultiChannelCovariantPatchBasis(feat_dim=12, out_ch=3, rank=6, n_cov_channels=3, hidden_dim=24).double()

    B = 2
    h_node = torch.randn(B, H * W, 12, dtype=torch.float64)
    j1 = flux_head(h_node, mesh)      # [B, 3, N_e]
    j2 = flux_head(h_node, mesh_f)    # [B, 3, N_e]
    assert (j1 * signs.view(1, 1, -1) - j2).abs().max().item() < 1e-13

    b1 = basis_gen(h_node, j1, mesh, part, fb)
    b2 = basis_gen(h_node, j2, mesh_f, part_f, fb_f)
    x_u = torch.randn(B * 3, H * W, dtype=torch.float64)
    sig_eff = torch.exp(torch.randn(B * 3, H * W, dtype=torch.float64) * 0.3)
    ds = torch.exp(torch.randn(B * 3, mesh.n_e, dtype=torch.float64) * 0.3)

    yu1, yj1 = subspace_flux_correct(x_u, j1.reshape(B * 3, -1), mesh, part, sig_eff, ds, b1, k_passes=2, alpha=0.85, sweep_mode="schwarz")
    yu2, yj2 = subspace_flux_correct(x_u, j2.reshape(B * 3, -1), mesh_f, part_f, sig_eff, ds, b2, k_passes=2, alpha=0.85, sweep_mode="schwarz")
    assert (yu1 - yu2).abs().max().item() < 1e-13
    assert (yj1 * signs.unsqueeze(0) - yj2).abs().max().item() < 1e-13

    # Also test fused SharedCovariantFluxAndBasis (fast_sphere_ops vs flipped general graph!)
    shared = SharedCovariantFluxAndBasis(feat_dim=12, out_ch=3, bottleneck_dim=8, hidden_dim=24, n_cov=3, with_basis=True, rank=6).double()
    sj1, ef1, dq1, sc1 = shared.forward_flux(h_node, mesh)
    sj2, ef2, dq2, sc2 = shared.forward_flux(h_node, mesh_f)
    assert (sj1 * signs.view(1, 1, -1) - sj2).abs().max().item() < 1e-13
    sb1 = shared.forward_basis(ef1, dq1, sc1, sj1, mesh, part, fb)
    sb2 = shared.forward_basis(ef2, dq2, sc2, sj2, mesh_f, part_f, fb_f)
    syu1, syj1 = subspace_flux_correct(x_u, sj1.reshape(B * 3, -1), mesh, part, sig_eff, ds, sb1, k_passes=2, alpha=0.85, sweep_mode="schwarz")
    syu2, syj2 = subspace_flux_correct(x_u, sj2.reshape(B * 3, -1), mesh_f, part_f, sig_eff, ds, sb2, k_passes=2, alpha=0.85, sweep_mode="schwarz")
    assert (syu1 - syu2).abs().max().item() < 1e-13
    assert (syj1 * signs.unsqueeze(0) - syj2).abs().max().item() < 1e-13


def test_ecco_natl_regional_model_all_modes_exact_budget_and_section_balance():
    """Verify synthetic rotated LLC90 Tile-10 North Atlantic mesh + all 7 modes + topological YC section balance!"""
    torch.manual_seed(33)
    H, W = 24, 24
    # Authentic LLC90 Tile-10 orientation: native y (row j) runs EAST-WEST (lon), native x (col i) runs NORTH-SOUTH (lat),
    # plus gentle curvilinear distortion so BOTH native x-faces AND y-faces cross the 26.5N parallel!
    jj, ii = np.meshgrid(np.linspace(0.0, 1.0, H), np.linspace(0.0, 1.0, W), indexing="ij")
    lat_2d = 10.0 + 52.0 * ii + 4.0 * np.sin(np.pi * jj)
    lon_2d = -80.0 + 75.0 * jj
    rA = 1e10 * np.cos(np.radians(lat_2d))
    wet = np.ones((H, W), dtype=bool)
    # Western & eastern continental coastlines + mid-basin island
    wet[:, :2] = False
    wet[:6, -3:] = False
    wet[14:17, 10:13] = False

    mesh, meta = build_natl_ecco_mesh(rA, wet, lat_2d, lon_2d, target_section_lat_deg=26.5, dtype=torch.float32)
    assert len(meta["section_edge_ids"]) > 10
    sec_e = torch.tensor(meta["section_edge_ids"], dtype=torch.long)
    sec_s = torch.tensor(meta["section_edge_signs"], dtype=torch.float32)
    north_mask = torch.tensor(meta["north_mask_flat"], dtype=torch.bool)

    x_in = torch.randn(2, 6, H, W)
    h_base = torch.randn(2, 1, H, W) * torch.tensor(wet, dtype=torch.float32).view(1, 1, H, W)

    for mode in RegionalOceanHeatModel.VALID_MODES:
        model = RegionalOceanHeatModel(in_ch=6, mesh=mesh, reconcile_mode=mode, feat_dim=16, k_passes=2)
        h_next, j_int = model(x_in, h_base)
        assert torch.isfinite(h_next).all()
        # Dry cells strictly zero
        dry = torch.tensor(~wet).view(1, 1, H, W).expand_as(h_next)
        assert h_next[dry].abs().max().item() == 0.0

        if mode != "unconstrained":
            # Exact global weighted heat budget conservation!
            dh = (h_next - h_base).reshape(2, H * W)
            glob_err = (mesh.w.unsqueeze(0) * dh).sum(dim=-1).abs().max().item()
            assert glob_err < 1e-5, f"{mode} global heat budget error {glob_err}"

        if j_int is not None:
            # EXACT North-of-section heat storage change === signed heat flux across preregistered interior section!
            dh = (h_next - h_base).reshape(2, H * W)
            north_storage = (mesh.w[north_mask].unsqueeze(0) * dh[:, north_mask]).sum(dim=-1)
            sec_inflow = (sec_s.unsqueeze(0) * j_int[:, sec_e]).sum(dim=-1)
            cut_err = (north_storage - sec_inflow).abs().max().item()
            assert cut_err < 1e-5, f"{mode} interior section cut balance error {cut_err}"


def test_external_baselines_fluxgnn_and_transolver_sphere():
    """Verify MeshFluxGNN exact 3-channel conservation + positivity and SphericalTransolver forward."""
    torch.manual_seed(17)
    H, W = 8, 16
    mesh = build_sphere_mesh(H, W, grid_type="legendre-gauss", dtype=torch.float32)
    u = torch.randn(2, 3, H, W)
    u[:, 0] = 98061.6 + 900.0 * u[:, 0]
    u[:, 1:] = 1e-5 * u[:, 1:]
    w2d = mesh.w.view(1, 1, H, W)
    m0 = (w2d * u.double()).sum(dim=(-2, -1))

    gnn = MeshFluxGNN(H, W, mesh, hidden_dim=32, num_layers=2)
    out_g, _ = gnn(u, return_aux=True)
    m1 = (w2d * out_g.double()).sum(dim=(-2, -1))
    assert float(((m1[:, 0] - m0[:, 0]).abs() / m0[:, 0].abs()).max().item()) < 1e-6
    assert float((m1[:, 1] - m0[:, 1]).abs().max().item()) < 1e-11
    assert float(out_g[:, 0].min().item()) > 0.0

    tr = SphericalTransolver(H, W, mesh, embed_dim=32, num_layers=2, heads=4, n_slices=8)
    out_t = tr(u)
    assert out_t.shape == u.shape and torch.isfinite(out_t).all()


def test_ecco_continental_barrier_and_section_divergence():
    """Verify exact 0.0 cross-continent Pacific->Atlantic leakage for LSFC vs nonzero for mean_fix."""
    from earth_bench.ecco_natl import RegionalOceanHeatModel, build_natl_ecco_mesh

    H, W = 16, 24
    wet = np.ones((H, W), dtype=bool)
    # 2-cell continental barrier (Central America) splitting Pacific (cols 0..6) vs Atlantic (cols 9..23)
    wet[:, 7:9] = False
    atl = wet.copy()
    atl[:, :9] = False
    pac = wet & (~atl)
    rA = np.where(wet, 1e10, 0.0)
    lat = np.linspace(15.0, 60.0, H)[:, None] * np.ones((1, W))
    lon = np.ones((H, 1)) * np.linspace(-110.0, -10.0, W)[None, :]

    mesh, meta = build_natl_ecco_mesh(rA, wet, lat, lon, target_section_lat_deg=26.5, basin_mask_2d=atl, dtype=torch.float32)
    assert meta["n_basin_cells"] == int(atl.sum())
    assert len(meta["section_edge_ids"]) > 0

    x_in = torch.randn(2, 9, H, W)
    h_base = torch.randn(2, 1, H, W) * torch.from_numpy(wet.astype(np.float32)).view(1, 1, H, W)
    pac_t = torch.from_numpy(pac)
    atl_t = torch.from_numpy(atl)

    for mode in ("mean_fix", "lsfc_fixed", "lsfc_learned"):
        m = RegionalOceanHeatModel(in_ch=9, mesh=mesh, reconcile_mode=mode, feat_dim=16, aux_out_ch=3, k_passes=1, fast_shared_edge=True)
        m.eval()
        with torch.no_grad():
            wet_f = (mesh.w > 0).float().view(1, 1, H, W)
            h_feat, raw_d, aux_d = m.trunk(x_in, wet_f)
            assert aux_d.shape == (2, 3, H, W)
            h0, j0, _ = m.reconcile_from_features(h_base, h_feat, raw_d)
            bump = torch.zeros_like(raw_d)
            bump[:, 0, pac_t] = 5.0
            h1, _, _ = m.reconcile_from_features(h_base, h_feat, raw_d + bump)
            atl_leak = float((h1[:, 0, atl_t] - h0[:, 0, atl_t]).abs().max().item())
            if mode == "mean_fix":
                assert atl_leak > 0.1, f"Expected global mean_fix to teleport across land, got {atl_leak}"
            else:
                assert atl_leak == 0.0, f"{mode} leaked {atl_leak} across continental barrier!"
                # Verify Gauss discrete divergence theorem on 26.5N Atlantic section!
                eids = torch.tensor(meta["section_edge_ids"], dtype=torch.long)
                esgn = torch.tensor(meta["section_edge_signs"], dtype=torch.float32)
                n_mask = torch.tensor(meta["north_mask_flat"], dtype=torch.bool).view(1, 1, H, W)
                w2d = mesh.w.view(1, 1, H, W)
                q_flux = (j0[:, eids] * esgn).sum(dim=-1)
                q_stor = (w2d * (h0 - h_base) * n_mask).sum(dim=(-3, -2, -1))
                assert torch.allclose(q_flux, q_stor, atol=1e-5), f"{mode} Gauss section mismatch: {(q_flux - q_stor).abs().max()}"


def test_ecco_strict_same_year_split_guard():
    """Verify _strict_same_year_valid rejects cross-year targets like 2015-12-31->2016-01-01."""
    from earth_bench.ecco_natl import _strict_same_year_valid

    sh = {
        "dates": ["2015-12-29", "2015-12-30", "2015-12-31", "2016-01-01"],
        "valid_step": torch.tensor([True, True, True, False]),
    }
    strict = _strict_same_year_valid(sh, 2015)
    assert strict.tolist() == [True, True, False, False]


def test_zalesak_zero_headroom_sub_epsilon_admissibility():
    """Verify exact Zalesak box admissibility even for flux=1e-31 when Q_minus=0."""
    from core_no.subspace_flux import build_rect_mesh, zalesak_box_limit_mesh

    mesh = build_rect_mesh(2, 2, periodic_x=False, periodic_y=False, dtype=torch.float64)
    u_base = torch.zeros(1, mesh.n_v, dtype=torch.float64)
    j = torch.zeros(1, mesh.n_e, dtype=torch.float64)
    j[0, 0] = 1e-31
    u_lim, j_lim, alpha_e = zalesak_box_limit_mesh(u_base, j, mesh, u_min=0.0, u_max=None)
    assert float(u_lim.min().item()) >= 0.0
    assert float(alpha_e[0, 0].item()) == 0.0
    assert float(j_lim.abs().max().item()) == 0.0


def test_exact_tiny_area_conservation_and_mesh_view_cache():
    """Verify zero area-floor conservation on (1e-31, 1-1e-31) mesh and cached fp64 mesh view reuse."""
    from core_no.subspace_flux import build_rect_mesh

    w2d = torch.tensor([[1e-31, 1.0 - 1e-31]], dtype=torch.float64)
    mesh_tiny = build_rect_mesh(1, 2, w_2d=w2d, periodic_x=False, periodic_y=False, dtype=torch.float64)
    du = mesh_tiny.div_B(torch.tensor([[1.0]], dtype=torch.float64))
    assert float((mesh_tiny.w * du).sum().abs().item()) < 1e-15

    mesh_f32 = build_rect_mesh(4, 4, periodic_x=False, periodic_y=False, dtype=torch.float32)
    v1 = mesh_f32.to(torch.device("cpu"), torch.float64)
    v2 = mesh_f32.to(torch.device("cpu"), torch.float64)
    assert v1 is v2




