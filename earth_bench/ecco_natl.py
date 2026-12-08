"""ECCO v4r4 Forced North Atlantic Heat-Budget & Interior-Section Transport Benchmark.

Preregistered Scientific Design (zero test-set leakage, independent section transport truth):
  - Domain: Native ECCO v4r4 LLC90 Tile 10 (connected North Atlantic subtropical-to-subpolar basin
    with authentic coastlines, islands, partial-cell bathymetry hFacC, and cell areas rA).
  - State: Vertically integrated full-depth ocean heat content H(t) [J/m^2], converted to
    anomalies relative to training-period (1992-2008) monthly climatology.
  - Exact Closed Budget Dynamics:
        H(t_{m+1}) = H(t_m) + dt_m * (TFLUX_m + Q_geo + B_ext * J_ext_m) + dt_m * B_int * J_int_m
    Every model receives IDENTICAL prescribed surface forcing (TFLUX + Q_geo) and open lateral
    boundary fluxes J_ext across the outer boundary of the North Atlantic cutout; interior face
    transports J_int (ADV_TH + DF_TH) are NEVER passed as future inputs!
  - Decisive Oral Endpoint:
        Signed heat transport (Petawatts, PW) across ONE preregistered coast-to-coast interior
        North Atlantic cross-section (~26.5N RAPID-equivalent) during held-out 2013-2017 months,
        alongside 1-, 3-, 6-, and 12-month regional heat-content anomaly RMSE & wall-clock latency.
  - Matched Comparators (sharing identical MaskedRegionalUNet trunk):
        unconstrained, mean_fix, probconserv, direct_fv_fct, v61_hdiv, lsfc_fixed, lsfc_learned,
        PLUS seasonal climatology & lagged transport-anomaly persistence!
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core_no.models_earth import MultiChannelCovariantFluxHead, MultiChannelCovariantPatchBasis
from core_no.subspace_flux import (
    ConservativeMesh,
    build_fixed_geometric_basis,
    build_rect_mesh,
    build_structured_patch_partition,
    hdiv_wiener_mesh,
    probconserv_mesh,
    subspace_flux_correct,
)


def build_natl_ecco_mesh(
    rA_2d: np.ndarray,
    wet_mask_2d: np.ndarray,
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
    target_section_lat_deg: float = 26.5,
    dtype: torch.dtype = torch.float64,
) -> Tuple[ConservativeMesh, Dict[str, object]]:
    """Build exact native LLC90 North Atlantic ConservativeMesh + topologically exact latitude section.

    IMPORTANT LLC90 GEOMETRY RULE (official ECCO v4r4 convention):
      On LLC90 Tiles 7-12 (including North Atlantic Tile 10), the native grid y-axis (`j`) runs
      east-west while x-axis (`i`) runs north-south! Therefore, we NEVER assume constant-row `j`
      equals constant latitude. Instead, we partition wet cells topologically into:
          North = { i in wet : YC_i >= target_section_lat_deg },
          South = { i in wet : YC_i <  target_section_lat_deg },
      and collect ALL active mesh edges (both native x-faces AND y-faces!) crossing South <-> North
      with exact signed inflow orientation sigma_e = +1 (entering North) or -1 (leaving North).
      By Gauss's discrete divergence theorem on `ConservativeMesh`:
          sum_{i in North} w_i (B J)_i === sum_{e in E_sec} sigma_e J_e  to machine precision
      identically on ANY rotated or curvilinear LLC90 tile!
    """
    H, W = rA_2d.shape
    wet = wet_mask_2d.astype(bool)
    rA_wet = np.where(wet, np.maximum(rA_2d.astype(np.float64), 0.0), 0.0)
    total_area_m2 = float(rA_wet.sum())
    w_2d = torch.tensor(rA_wet / max(total_area_m2, 1e-30), dtype=dtype)
    mesh = build_rect_mesh(H, W, w_2d=w_2d, periodic_x=False, periodic_y=False, dtype=dtype)
    mesh.geometry_name = "ecco_llc90_natl"
    mesh.cell_coords = torch.tensor(
        np.stack([np.radians(lat_2d).reshape(-1), np.radians(lon_2d).reshape(-1)], axis=-1),
        dtype=dtype,
    )

    # Topologically exact latitude cut using actual geographic cell-center latitudes YC (`lat_2d`):
    north_mask_2d = wet & (lat_2d >= float(target_section_lat_deg))
    south_mask_2d = wet & (lat_2d < float(target_section_lat_deg))
    north_flat = north_mask_2d.reshape(-1)
    south_flat = south_mask_2d.reshape(-1)

    u_np = mesh.u_idx.cpu().numpy()
    v_np = mesh.v_idx.cpu().numpy()
    lat_flat = lat_2d.reshape(-1)
    sec_edges: List[int] = []
    sec_signs: List[float] = []  # +1 if edge u->v enters North (northward transport!), -1 if v->u enters North
    sec_mid_lats: List[float] = []
    for eid in range(mesh.n_e):
        eu = int(u_np[eid])
        ev = int(v_np[eid])
        if south_flat[eu] and north_flat[ev]:
            sec_edges.append(eid)
            sec_signs.append(1.0)
            sec_mid_lats.append(0.5 * float(lat_flat[eu] + lat_flat[ev]))
        elif north_flat[eu] and south_flat[ev]:
            sec_edges.append(eid)
            sec_signs.append(-1.0)
            sec_mid_lats.append(0.5 * float(lat_flat[eu] + lat_flat[ev]))

    meta = {
        "total_area_m2": total_area_m2,
        "n_wet_cells": int(wet.sum()),
        "n_north_cells": int(north_mask_2d.sum()),
        "n_south_cells": int(south_mask_2d.sum()),
        "n_active_edges": int(mesh.n_e),
        "target_section_lat_deg": float(target_section_lat_deg),
        "section_mean_lat_deg": float(np.mean(sec_mid_lats)) if sec_mid_lats else float("nan"),
        "section_edge_ids": sec_edges,
        "section_edge_signs": sec_signs,
        "north_mask_flat": north_flat.tolist(),
    }
    return mesh, meta


class MaskedRegionalUNetTrunk(nn.Module):
    """Geometry-aware masked 2D residual UNet trunk for native LLC90 regional ocean hindcasts."""

    def __init__(self, in_ch: int, feat_dim: int = 64):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, feat_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1),
            nn.GELU(),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim * 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_dim * 2, feat_dim * 2, 3, padding=1),
            nn.GELU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(feat_dim * 2, feat_dim * 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_dim * 2, feat_dim * 2, 3, padding=1),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(feat_dim * 4, feat_dim * 2, 3, padding=1),
            nn.GELU(),
        )
        self.up0 = nn.Sequential(
            nn.Conv2d(feat_dim * 3, feat_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1),
            nn.GELU(),
        )
        self.res_head = nn.Conv2d(feat_dim, 1, 1)

    def forward(self, x: torch.Tensor, wet_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m0 = wet_mask
        h0 = self.in_proj(x * m0) * m0
        h1 = self.down1(h0)
        h2 = self.down2(h1)
        u1 = F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, h1], dim=1))
        u0 = F.interpolate(u1, size=h0.shape[-2:], mode="bilinear", align_corners=False)
        h_out = (self.up0(torch.cat([u0, h0], dim=1)) + h0) * m0
        raw_delta = self.res_head(h_out) * m0
        return h_out, raw_delta


class RegionalOceanHeatModel(nn.Module):
    """Unified ECCO v4r4 North Atlantic Heat-Budget Model across all 7 matched comparators.

    Given previous heat content H_t and prescribed source-adjusted base:
        H_base = H_t + dt * (TFLUX + Q_geo + B_ext * J_ext),
    every conservative model predicts an exact interior horizontal flux redistribution:
        H_{t+1} = H_base + B_int * J_int,
    closing the exact regional heat budget while outputting directly measurable interior-section
    heat transport (PW) across the preregistered North Atlantic section!
    """

    VALID_MODES = (
        "unconstrained",
        "mean_fix",
        "probconserv",
        "direct_fv_fct",
        "v61_hdiv",
        "lsfc_fixed",
        "lsfc_learned",
    )

    def __init__(
        self,
        in_ch: int,
        mesh: ConservativeMesh,
        reconcile_mode: str = "lsfc_learned",
        feat_dim: int = 64,
        patch_size: int = 4,
        patch_stride: int = 2,
        subspace_rank: int = 6,
        k_passes: int = 2,
        lsfc_alpha: float = 0.85,
        sweep_mode: str = "schwarz",
    ):
        super().__init__()
        assert reconcile_mode in self.VALID_MODES
        assert mesh.grid_shape is not None
        self.H, self.W = mesh.grid_shape
        self.mesh = mesh
        self.reconcile_mode = reconcile_mode
        self.feat_dim = int(feat_dim)
        self.k_passes = int(k_passes)
        self.lsfc_alpha = float(lsfc_alpha)
        self.sweep_mode = sweep_mode

        self.trunk = MaskedRegionalUNetTrunk(in_ch=in_ch, feat_dim=feat_dim)
        self.partition = None
        self.fixed_bases = None
        if reconcile_mode in ("lsfc_fixed", "lsfc_learned"):
            self.partition = build_structured_patch_partition(
                mesh, patch_h=patch_size, patch_w=patch_size,
                stride_h=patch_stride, stride_w=patch_stride, dtype=torch.float32,
            )
            self.fixed_bases = build_fixed_geometric_basis(
                mesh, self.partition, rank=subspace_rank, dtype=torch.float32,
            )

        if reconcile_mode in ("probconserv", "v61_hdiv", "lsfc_fixed", "lsfc_learned"):
            self.sigma_head = nn.Conv2d(feat_dim, 1, 1)
            nn.init.zeros_(self.sigma_head.weight)
            nn.init.constant_(self.sigma_head.bias, -1.0)
        if reconcile_mode in ("v61_hdiv", "lsfc_fixed", "lsfc_learned"):
            self.du_head = nn.Conv2d(feat_dim, 1, 1)
            nn.init.zeros_(self.du_head.weight)
            nn.init.constant_(self.du_head.bias, 1.5)
            self.mob_head = nn.Conv2d(feat_dim, 1, 1)
            nn.init.zeros_(self.mob_head.weight)
            nn.init.constant_(self.mob_head.bias, 0.0)
            self.log_ell2 = nn.Parameter(torch.tensor([math.log(0.02)]))
        if reconcile_mode in ("direct_fv_fct", "v61_hdiv", "lsfc_fixed", "lsfc_learned"):
            self.pot_head = nn.Conv2d(feat_dim, 1, 1)
            nn.init.normal_(self.pot_head.weight, std=0.02)
            nn.init.zeros_(self.pot_head.bias)
            flux_hid = 72 if reconcile_mode == "direct_fv_fct" else 48
            self.flux_head = MultiChannelCovariantFluxHead(feat_dim=feat_dim, out_ch=1, hidden_dim=flux_hid, n_cov=4)
        if reconcile_mode == "lsfc_learned":
            self.basis_gen = MultiChannelCovariantPatchBasis(
                feat_dim=feat_dim, out_ch=1, rank=subspace_rank, n_cov_channels=4, hidden_dim=48, include_geo_skip=True
            )
        else:
            self.basis_gen = None

    def sync_mesh_device(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.mesh = self.mesh.to(device=device, dtype=dtype)
        if self.partition is not None:
            self.partition = self.partition.to(device=device, dtype=dtype)
        if self.fixed_bases is not None:
            self.fixed_bases = [fb.to(device=device, dtype=dtype) for fb in self.fixed_bases]

    def forward(
        self,
        x_in: torch.Tensor,
        h_base_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Predict next normalized heat content H_{t+1} and interior horizontal flux J_int [B, N_e]."""
        B, _, H, W = h_base_norm.shape
        N_v = H * W
        dev, dt = h_base_norm.device, h_base_norm.dtype
        if self.mesh.w.device != dev or self.mesh.w.dtype != dt:
            self.sync_mesh_device(dev, dt)

        wet_mask = (self.mesh.w > 0).to(dt).view(1, 1, H, W)
        h_feat, raw_delta = self.trunk(x_in, wet_mask)
        mode = self.reconcile_mode
        if mode == "unconstrained":
            return (h_base_norm + raw_delta) * wet_mask, None

        r_flat = raw_delta.reshape(B, N_v)
        w_flat = self.mesh.w
        if mode == "mean_fix":
            mean_r = (w_flat.unsqueeze(0) * r_flat).sum(dim=-1, keepdim=True)
            du = (r_flat - mean_r) * (w_flat > 0).to(dt).unsqueeze(0)
            return h_base_norm + du.view(B, 1, H, W), None

        if mode == "probconserv":
            sig2 = (F.softplus(self.sigma_head(h_feat)) + 1e-3).reshape(B, N_v)
            du = probconserv_mesh(r_flat, sig2, self.mesh)
            return h_base_norm + du.view(B, 1, H, W), None

        h_node = h_feat.reshape(B, self.feat_dim, N_v).transpose(1, 2)
        u_i, v_i = self.mesh.u_idx, self.mesh.v_idx
        n_wet = max(1.0, float((w_flat > 0).sum().item()))
        wu, wv = w_flat[u_i], w_flat[v_i]
        w_harm = ((2.0 * wu * wv) / (wu + wv).clamp_min(1e-30)).unsqueeze(0)
        phi_pot = self.pot_head(h_feat).reshape(B, N_v)
        j_pot = (w_harm * (n_wet * 0.25)) * (phi_pot[:, v_i] - phi_pot[:, u_i])
        j_prior = j_pot.unsqueeze(1) + self.flux_head(h_node, self.mesh)  # [B, 1, N_e]

        if mode == "direct_fv_fct":
            j_final = j_prior[:, 0, :]
            du = self.mesh.div_B(j_final)
            return h_base_norm + du.view(B, 1, H, W), j_final

        sig2 = (F.softplus(self.sigma_head(h_feat)) + 1e-3).reshape(B, N_v)
        du_v = (0.1 + 10.0 * torch.sigmoid(self.du_head(h_feat))).reshape(B, N_v)
        lam_loc = du_v / (du_v + sig2)
        sig_eff = (du_v * sig2) / (du_v + sig2)
        ell2 = torch.exp(self.log_ell2).clamp(1e-4, 0.25)
        mob_node = (0.25 + 1.5 * torch.sigmoid(self.mob_head(h_feat))).reshape(B, N_v) * ell2 * sig_eff.detach()
        u_i, v_i = self.mesh.u_idx, self.mesh.v_idx
        n_wet = float((w_flat > 0).sum().item())
        wu, wv = w_flat[u_i], w_flat[v_i]
        w_harm = ((2.0 * wu * wv) / (wu + wv).clamp_min(1e-30)).unsqueeze(0)
        ds_edge = (0.5 * (mob_node[:, u_i] + mob_node[:, v_i]) * (w_harm * n_wet * 0.25)).clamp_min(1e-10)

        du_e = 0.5 * (du_v[:, u_i] + du_v[:, v_i])
        sig_e = 0.5 * (sig2[:, u_i] + sig2[:, v_i])
        j0_gated = (du_e / (du_e + sig_e)) * j_prior[:, 0, :]

        if mode == "v61_hdiv":
            du, _, j_final = hdiv_wiener_mesh(r_flat, sig2, du_v, ds_edge, self.mesh, j0=j0_gated, tol=1e-5, max_iter=100)
        else:
            x_u = lam_loc * r_flat
            bases = (
                self.fixed_bases
                if mode == "lsfc_fixed"
                else self.basis_gen(h_node, j0_gated.unsqueeze(1), self.mesh, self.partition, self.fixed_bases)
            )
            du, j_final = subspace_flux_correct(
                x_u, j0_gated, self.mesh, self.partition, sig_eff, ds_edge, bases,
                k_passes=self.k_passes, alpha=self.lsfc_alpha, sweep_mode=self.sweep_mode,
            )
        return h_base_norm + du.view(B, 1, H, W), j_final
