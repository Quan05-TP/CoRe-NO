"""ECCO v4r4 Forced North Atlantic Heat-Budget & 26.5N RAPID-MOCHA Transport Benchmark.

Preregistered Scientific Design (zero test-set leakage, independent section transport truth):
  - Domain: Stitched native ECCO v4r4 LLC90 Tile 10 (West) + Tile 2 (East), cropped to 88 x 128
    (lat [11.44N, 71.41N], lon [-119.35W, +12.54E], wet lon [-116.59W, +12.54E]), covering the
    coast-to-coast North Atlantic (Florida to Morocco at 26.5N RAPID-MOCHA, Gulf Stream, Labrador Sea,
    Subpolar Gyre) PLUS land-separated ocean basins (263-cell Eastern Pacific west of Central America
    and 3 small Canadian Arctic channels totaling 61 cells).
  - Exact Closed Daily Finite-Volume Budget Dynamics (verified to ~1.1e-4 relative RMS):
        H(t_{d+1}) = H_base(t_d) + (dt / rA) * div_int(F_int(t_d)),
        H_base(t_d) = H(t_d) + dt * (TFLUX(t_d) + F_open_bdry(t_d)).
    Every model receives IDENTICAL observable state (H_anom, H_u300_anom, SST_anom, ETAN) and
    prescribed external forcing (TFLUX, F_open_bdry, Depth, sin/cos day-of-year).
    Interior horizontal heat fluxes F_int (ADV_TH + DF_TH) are NEVER passed as inputs!
  - Closed-Loop Autoregressive Rollouts (1d, 5d, 15d, 30d) on 100% Held-Out Year 2017:
      Train: 2014-2015 | Val: 2016 | Held-Out Test: 2017 (zero leakage across year boundaries).
  - Decisive Oral Endpoints:
      1. Held-out 2017 signed coast-to-coast 26.5N RAPID-MOCHA heat transport (PW): bias, RMSE,
         Pearson r across 1d / 5d / 15d / 30d horizons (both direct flux integral and storage-inferred).
      2. Held-out 2017 full-depth heat-content anomaly RMSE (GJ/m^2) at 1d / 5d / 15d / 30d.
      3. Real-Earth Continental-Barrier Teleportation Test: inject +1 GJ/m^2 perturbation in the
         Eastern Pacific (west of Mexico/Central America) -> measure spurious heat leakage into the
         North Atlantic (strictly 0.0 for LSFC vs large cross-continent leakage for global projections!).
      4. Geophysical Baselines: Pure-Forcing (Zero-Transport), Persistence, Seasonal Climatology
         (fit strictly on 2014-2015 Train), and Storage-Inferred Section Transport.
      5. Checkpoint-matched eval() latency (b=1 & b=16, p50/p95 ms, peak VRAM, PCG true residual).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from core_no.models_earth import (
    MultiChannelCovariantFluxHead,
    MultiChannelCovariantPatchBasis,
    SharedCovariantFluxAndBasis,
)
from core_no.subspace_flux import (
    ConservativeMesh,
    build_fixed_geometric_basis,
    build_rect_mesh,
    build_structured_patch_partition,
    hdiv_wiener_mesh,
    probconserv_mesh,
    subspace_flux_correct,
)

DT_DAY = 86400.0


def build_natl_ecco_mesh(
    rA_2d: np.ndarray,
    wet_mask_2d: np.ndarray,
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
    target_section_lat_deg: float = 26.5,
    basin_mask_2d: Optional[np.ndarray] = None,
    dyG_w_2d: Optional[np.ndarray] = None,
    dxC_w_2d: Optional[np.ndarray] = None,
    dxG_s_2d: Optional[np.ndarray] = None,
    dyC_s_2d: Optional[np.ndarray] = None,
    dtype: torch.dtype = torch.float64,
) -> Tuple[ConservativeMesh, Dict[str, object]]:
    """Build exact native LLC90 North Atlantic ConservativeMesh + topologically exact latitude section.

    Works on BOTH native rotated Tile 10 AND stitched Tile 10 + Tile 2 grids:
      - Partitions the target basin (`basin_mask_2d`, defaulting to `wet_mask_2d`) into:
            North = { i in basin : YC_i >= target_section_lat_deg },
            South = { i in basin : YC_i <  target_section_lat_deg },
        and collects ALL active mesh edges crossing South <-> North with signed inflow orientation
        sigma_e = +1 (entering North, i.e., northward heat transport!) or -1 (leaving North).
      - By Gauss's discrete divergence theorem on `ConservativeMesh`:
            sum_{i in North} w_i (B J)_i === sum_{e in E_sec} sigma_e J_e  to machine precision!
    """
    H, W = rA_2d.shape
    wet = wet_mask_2d.astype(bool)
    basin = wet if basin_mask_2d is None else (wet & basin_mask_2d.astype(bool))
    rA_wet = np.where(wet, np.maximum(rA_2d.astype(np.float64), 0.0), 0.0)
    total_area_m2 = float(rA_wet.sum())
    w_2d = torch.tensor(rA_wet / max(total_area_m2, 1e-30), dtype=dtype)
    mesh = build_rect_mesh(H, W, w_2d=w_2d, periodic_x=False, periodic_y=False, dtype=dtype)
    mesh.geometry_name = "ecco_llc90_natl"
    mesh.cell_coords = torch.tensor(
        np.stack([np.radians(lat_2d).reshape(-1), np.radians(lon_2d).reshape(-1)], axis=-1),
        dtype=dtype,
    )

    # Exact discrete Riemannian metric Hodge star c_e = L_face / d_center (normalized by total_area)
    if (
        dyG_w_2d is not None and dxC_w_2d is not None
        and dxG_s_2d is not None and dyC_s_2d is not None
    ):
        u_np = mesh.u_idx.cpu().numpy()
        v_np = mesh.v_idx.cpu().numpy()
        hodge = np.ones(mesh.n_e, dtype=np.float64)
        for eid in range(mesh.n_e):
            eu, ev = int(u_np[eid]), int(v_np[eid])
            ru, cu = divmod(eu, W)
            rv, cv = divmod(ev, W)
            if ru == rv and cv == cu + 1:
                # Western face of (rv, cv)
                ratio = float(dyG_w_2d[rv, cv]) / max(float(dxC_w_2d[rv, cv]), 1.0)
            elif cu == cv and rv == ru + 1:
                # Southern face of (rv, cv)
                ratio = float(dxG_s_2d[rv, cv]) / max(float(dyC_s_2d[rv, cv]), 1.0)
            else:
                ratio = 1.0
            hodge[eid] = max(ratio, 1e-3)
        # Scale consistently with mesh.w (sum == 1.0) so operator conditioning matches sphere LB!
        hodge = hodge / max(float(np.mean(hodge)), 1e-12)
        mesh.edge_hodge = torch.tensor(hodge, dtype=dtype)
    else:
        mesh.edge_hodge = torch.ones(mesh.n_e, dtype=dtype)

    north_mask_2d = basin & (lat_2d >= float(target_section_lat_deg))
    south_mask_2d = basin & (lat_2d < float(target_section_lat_deg))
    north_flat = north_mask_2d.reshape(-1)
    south_flat = south_mask_2d.reshape(-1)

    u_np = mesh.u_idx.cpu().numpy()
    v_np = mesh.v_idx.cpu().numpy()
    lat_flat = lat_2d.reshape(-1)
    sec_edges: List[int] = []
    sec_signs: List[float] = []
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
        "n_basin_cells": int(basin.sum()),
        "n_north_cells": int(north_mask_2d.sum()),
        "n_south_cells": int(south_mask_2d.sum()),
        "n_active_edges": int(mesh.n_e),
        "target_section_lat_deg": float(target_section_lat_deg),
        "section_mean_lat_deg": float(np.mean(sec_mid_lats)) if sec_mid_lats else float("nan"),
        "section_edge_ids": sec_edges,
        "section_edge_signs": sec_signs,
        "north_mask_flat": north_flat.tolist(),
        "basin_mask_flat": basin.reshape(-1).tolist(),
    }
    return mesh, meta


class MaskedRegionalUNetTrunk(nn.Module):
    """Geometry-aware masked 2D residual UNet trunk for native LLC90 regional ocean hindcasts."""

    def __init__(self, in_ch: int, feat_dim: int = 64, aux_out_ch: int = 0):
        super().__init__()
        self.aux_out_ch = int(aux_out_ch)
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
        self.aux_head = nn.Conv2d(feat_dim, aux_out_ch, 1) if aux_out_ch > 0 else None

    def forward(self, x: torch.Tensor, wet_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        m0 = wet_mask
        h0 = self.in_proj(x * m0) * m0
        h1 = self.down1(h0)
        h2 = self.down2(h1)
        u1 = F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, h1], dim=1))
        u0 = F.interpolate(u1, size=h0.shape[-2:], mode="bilinear", align_corners=False)
        h_out = (self.up0(torch.cat([u0, h0], dim=1)) + h0) * m0
        raw_delta = self.res_head(h_out) * m0
        aux_delta = (self.aux_head(h_out) * m0) if self.aux_head is not None else None
        return h_out, raw_delta, aux_delta


class RegionalOceanHeatModel(nn.Module):
    """Unified ECCO v4r4 North Atlantic Heat-Budget Model across all 7 matched comparators.

    Given previous normalized heat content H_t and prescribed source-adjusted base:
        H_base = H_t + dt * (TFLUX + F_open_bdry) / H_scale,
    every conservative model predicts an exact interior horizontal flux redistribution:
        H_{t+1} = H_base + B_int * J_int,
    closing the exact regional heat budget on every wet connected basin independently (zero cross-land
    teleportation!) while outputting directly measurable interior-section heat transport (PW) across
    the preregistered 26.5N RAPID-MOCHA Atlantic section!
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
        aux_out_ch: int = 0,
        patch_size: int = 4,
        patch_stride: int = 2,
        subspace_rank: int = 6,
        k_passes: int = 1,
        lsfc_alpha: float = 0.85,
        sweep_mode: str = "schwarz",
        v61_solve_fp64: bool = False,
        fast_shared_edge: bool = True,
    ):
        super().__init__()
        assert reconcile_mode in self.VALID_MODES
        assert mesh.grid_shape is not None
        self.H, self.W = mesh.grid_shape
        self.mesh = mesh
        self.reconcile_mode = reconcile_mode
        self.feat_dim = int(feat_dim)
        self.aux_out_ch = int(aux_out_ch)
        self.k_passes = int(k_passes)
        self.lsfc_alpha = float(lsfc_alpha)
        self.sweep_mode = sweep_mode
        self.v61_solve_fp64 = bool(v61_solve_fp64)
        self.fast_shared_edge = bool(fast_shared_edge)

        self.trunk = MaskedRegionalUNetTrunk(in_ch=in_ch, feat_dim=feat_dim, aux_out_ch=aux_out_ch)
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
            self.log_ell2 = nn.Parameter(torch.tensor([math.log(0.15)]))
        if reconcile_mode in ("direct_fv_fct", "v61_hdiv", "lsfc_fixed", "lsfc_learned"):
            self.pot_head = nn.Conv2d(feat_dim, 1, 1)
            nn.init.normal_(self.pot_head.weight, std=0.01)
            nn.init.zeros_(self.pot_head.bias)
            if self.fast_shared_edge:
                flux_hid = 64 if reconcile_mode == "direct_fv_fct" else 48
                self.shared_edge = SharedCovariantFluxAndBasis(
                    feat_dim=feat_dim, out_ch=1, bottleneck_dim=24, hidden_dim=flux_hid,
                    n_cov=4, with_basis=(reconcile_mode == "lsfc_learned"),
                    rank=subspace_rank, include_geo_skip=True,
                )
                self.flux_head = None
                self.basis_gen = None
            else:
                self.shared_edge = None
                flux_hid = 72 if reconcile_mode == "direct_fv_fct" else 48
                self.flux_head = MultiChannelCovariantFluxHead(feat_dim=feat_dim, out_ch=1, hidden_dim=flux_hid, n_cov=4)
                self.basis_gen = (
                    MultiChannelCovariantPatchBasis(
                        feat_dim=feat_dim, out_ch=1, rank=subspace_rank, n_cov_channels=4, hidden_dim=48, include_geo_skip=True
                    )
                    if reconcile_mode == "lsfc_learned" else None
                )
        else:
            self.shared_edge = None
            self.flux_head = None
            self.basis_gen = None

    def sync_mesh_device(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.mesh = self.mesh.to(device=device, dtype=dtype)
        if self.partition is not None:
            self.partition = self.partition.to(device=device, dtype=dtype)
        if self.fixed_bases is not None:
            self.fixed_bases = [fb.to(device=device, dtype=dtype) for fb in self.fixed_bases]

    def reconcile_from_features(
        self,
        h_base_norm: torch.Tensor,
        h_feat: torch.Tensor,
        raw_delta: torch.Tensor,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """Reconcile predicted heat tendency from frozen trunk features (exposes Intervention A)."""
        B, _, H, W = h_base_norm.shape
        N_v = H * W
        dev, dt = h_base_norm.device, h_base_norm.dtype
        if self.mesh.w.device != dev or self.mesh.w.dtype != dt:
            self.sync_mesh_device(dev, dt)

        wet_mask = (self.mesh.w > 0).to(dt).view(1, 1, H, W)
        mode = self.reconcile_mode
        aux: Dict[str, torch.Tensor] = {}

        if mode == "unconstrained":
            return (h_base_norm + raw_delta) * wet_mask, None, aux

        r_flat = raw_delta.reshape(B, N_v)
        w_flat = self.mesh.w
        if mode == "mean_fix":
            mean_r = (w_flat.unsqueeze(0) * r_flat).sum(dim=-1, keepdim=True)
            du = (r_flat - mean_r) * (w_flat > 0).to(dt).unsqueeze(0)
            if return_aux:
                aux["h_raw_norm"] = (h_base_norm + raw_delta) * wet_mask
            return (h_base_norm + du.view(B, 1, H, W)) * wet_mask, None, aux

        if mode == "probconserv":
            sig2 = (F.softplus(self.sigma_head(h_feat)) + 1e-3).reshape(B, N_v)
            du = probconserv_mesh(r_flat, sig2, self.mesh)
            if return_aux:
                aux["h_raw_norm"] = (h_base_norm + raw_delta) * wet_mask
            return (h_base_norm + du.view(B, 1, H, W)) * wet_mask, None, aux

        h_node = h_feat.reshape(B, self.feat_dim, N_v).transpose(1, 2)
        u_i, v_i = self.mesh.u_idx, self.mesh.v_idx
        c_e = self.mesh.edge_hodge.to(device=dev, dtype=dt).unsqueeze(0)
        n_wet = max(1.0, float((w_flat > 0).sum().item()))
        wu, wv = w_flat[u_i], w_flat[v_i]
        w_harm = ((2.0 * wu * wv) / (wu + wv).clamp_min(1e-30)).unsqueeze(0)
        # Flux potential scale O(w_harm * c_e) so div_B(j_pot) = O(D^2 phi) matches raw_delta scale!
        scale_j = w_harm * c_e * 2.0
        # Elliptic screening mobility scale O(c_e * 0.12) so screening length ell ~ 5-14 cells!
        scale_ds = w_harm * c_e * (n_wet * 0.12)

        phi_pot = self.pot_head(h_feat).reshape(B, N_v)
        j_pot = scale_j * (phi_pot[:, v_i] - phi_pot[:, u_i])
        if self.fast_shared_edge:
            j_loc, e_feat_s, dq_bnd_s, scale_e_s = self.shared_edge.forward_flux(h_node, self.mesh)
        else:
            j_loc = self.flux_head(h_node, self.mesh)
        j_prior = j_pot.unsqueeze(1) + j_loc  # [B, 1, N_e]

        if mode == "direct_fv_fct":
            j_final = j_prior[:, 0, :]
            du = self.mesh.div_B(j_final)
            return (h_base_norm + du.view(B, 1, H, W)) * wet_mask, j_final, aux

        sig2 = (F.softplus(self.sigma_head(h_feat)) + 1e-3).reshape(B, N_v)
        du_v = (0.1 + 10.0 * torch.sigmoid(self.du_head(h_feat))).reshape(B, N_v)
        lam_loc = du_v / (du_v + sig2)
        sig_eff = (du_v * sig2) / (du_v + sig2)
        ell2 = torch.exp(self.log_ell2).clamp(1e-4, 1.0)
        mob_node = (0.25 + 1.5 * torch.sigmoid(self.mob_head(h_feat))).reshape(B, N_v) * ell2 * sig_eff.detach()
        ds_edge = (0.5 * (mob_node[:, u_i] + mob_node[:, v_i]) * scale_ds).clamp_min(1e-10)

        du_e = 0.5 * (du_v[:, u_i] + du_v[:, v_i])
        sig_e = 0.5 * (sig2[:, u_i] + sig2[:, v_i])
        j0_gated = (du_e / (du_e + sig_e)) * j_prior[:, 0, :]

        if mode == "v61_hdiv":
            du, _, j_final = hdiv_wiener_mesh(
                r_flat, sig2, du_v, ds_edge, self.mesh, j0=j0_gated,
                tol=1e-10 if self.v61_solve_fp64 else 1e-5,
                max_iter=600 if self.v61_solve_fp64 else 250,
                solve_fp64=self.v61_solve_fp64,
            )
        else:
            x_u = lam_loc * r_flat
            if mode == "lsfc_fixed":
                bases = self.fixed_bases
            elif self.fast_shared_edge:
                bases = self.shared_edge.forward_basis(
                    e_feat_s, dq_bnd_s, scale_e_s, j0_gated.unsqueeze(1), self.mesh, self.partition, self.fixed_bases
                )
            else:
                bases = self.basis_gen(h_node, j0_gated.unsqueeze(1), self.mesh, self.partition, self.fixed_bases)
            du, j_final = subspace_flux_correct(
                x_u, j0_gated, self.mesh, self.partition, sig_eff, ds_edge, bases,
                k_passes=self.k_passes, alpha=self.lsfc_alpha, sweep_mode=self.sweep_mode,
                anchor_prior=True, solve_gram_fp64=True,
            )

        if return_aux:
            aux["h_raw_norm"] = (h_base_norm + raw_delta) * wet_mask
            aux["h_prior_norm"] = (h_base_norm + self.mesh.div_B(j_prior[:, 0, :]).view(B, 1, H, W)) * wet_mask
        return (h_base_norm + du.view(B, 1, H, W)) * wet_mask, j_final, aux

    def forward(
        self,
        x_in: torch.Tensor,
        h_base_norm: torch.Tensor,
        return_aux: bool = False,
    ):
        """Predict next normalized heat content H_{t+1} and interior horizontal flux J_int [B, N_e].

        Backward-compatible signature:
          - If `aux_out_ch == 0` and `not return_aux`: returns `(h_next_norm, j_final)`.
          - If `return_aux=True`: returns `(h_next_norm, j_final, aux)` where `aux` also includes
            `aux_delta` (if `aux_out_ch > 0`), `h_raw_norm`, and `h_prior_norm`.
        """
        dev, dt = h_base_norm.device, h_base_norm.dtype
        if self.mesh.w.device != dev or self.mesh.w.dtype != dt:
            self.sync_mesh_device(dev, dt)
        wet_mask = (self.mesh.w > 0).to(dt).view(1, 1, self.H, self.W)
        h_feat, raw_delta, aux_delta = self.trunk(x_in, wet_mask)
        h_next, j_final, aux = self.reconcile_from_features(h_base_norm, h_feat, raw_delta, return_aux=return_aux)
        if return_aux:
            if aux_delta is not None:
                aux["aux_delta"] = aux_delta
            return h_next, j_final, aux
        if self.aux_out_ch > 0:
            return h_next, j_final, aux_delta
        return h_next, j_final


# ==============================================================================
# BENCHMARK DRIVER: LOAD STITCHED ECCO v4r4, TRAIN 7 COMPARATORS, SCORE 2017
# ==============================================================================

def _strict_same_year_valid(sh: Dict[str, object], yr: int) -> np.ndarray:
    """Enforce strictly same-year consecutive daily transitions: d_cur.year == yr AND d_nxt.year == yr."""
    valid_raw = sh["valid_step"].numpy().astype(bool)
    dates = sh["dates"]
    N = len(dates)
    out = np.zeros(N, dtype=bool)
    for i in range(N - 1):
        if not valid_raw[i]:
            continue
        d0 = datetime.date.fromisoformat(dates[i])
        d1 = datetime.date.fromisoformat(dates[i + 1])
        if d0.year == yr and d1.year == yr and (d1 - d0).days == 1:
            out[i] = True
    return out


def _build_split_tensors(
    dataset: Dict[str, object],
    years: List[int],
    stats: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Build contiguous valid daily segments per year (strictly ZERO crossing across gaps or years!)."""
    grid = dataset["grid"]
    wet = grid["wet"].numpy().astype(bool)
    rA = grid["rA"].numpy().astype(np.float64)
    Depth = grid["Depth"].numpy().astype(np.float64)
    H_c, W_c = wet.shape

    strict_valid_by_yr = {yr: _strict_same_year_valid(dataset["years"][yr], yr) for yr in years}

    if stats is None:
        # Compute training-period climatological means & scales STRICTLY on training years!
        H_list, H3_list, SST_list, ET_list, TF_list, FB_list, dH_list = [], [], [], [], [], [], []
        for yr in years:
            sh = dataset["years"][yr]
            v = strict_valid_by_yr[yr]
            H_y = sh["H"].numpy().astype(np.float64)
            H3_y = sh["H_upper300"].numpy().astype(np.float64)
            SST_y = sh["SST"].numpy().astype(np.float64)
            ET_y = sh["ETAN"].numpy().astype(np.float64)
            TF_y = sh["TFLUX"].numpy().astype(np.float64)
            FB_y = sh["F_open_bdry"].numpy().astype(np.float64)
            H_list.append(H_y[:-1][v[:-1]])
            H3_list.append(H3_y[:-1][v[:-1]])
            SST_list.append(SST_y[:-1][v[:-1]])
            ET_list.append(ET_y[:-1][v[:-1]])
            TF_list.append(TF_y[:-1][v[:-1]])
            FB_list.append(FB_y[:-1][v[:-1]])
            # Interior flux divergence signal = H(t+1) - H(t) - dt*(TFLUX + F_bdry)
            dH_int = (H_y[1:] - H_y[:-1] - DT_DAY * (TF_y[:-1] + FB_y[:-1]))[v[:-1]]
            dH_list.append(dH_int)

        H_all = np.concatenate(H_list, axis=0)
        H3_all = np.concatenate(H3_list, axis=0)
        SST_all = np.concatenate(SST_list, axis=0)
        ET_all = np.concatenate(ET_list, axis=0)
        TF_all = np.concatenate(TF_list, axis=0)
        FB_all = np.concatenate(FB_list, axis=0)
        dH_all = np.concatenate(dH_list, axis=0)

        # Per-cell temporal mean (anomaly reference, strictly wet) + global area-weighted std
        w_norm = np.where(wet, rA, 0.0)
        w_norm = w_norm / max(w_norm.sum(), 1e-30)

        def _wstd(arr: np.ndarray) -> float:
            return float(np.sqrt(np.mean(np.sum(w_norm[None, :, :] * (arr ** 2), axis=(1, 2)))))

        H_mean = np.where(wet, H_all.mean(axis=0), 0.0)
        H3_mean = np.where(wet, H3_all.mean(axis=0), 0.0)
        SST_mean = np.where(wet, SST_all.mean(axis=0), 0.0)
        ET_mean = np.where(wet, ET_all.mean(axis=0), 0.0)

        # Fit 2-harmonic seasonal climatology on Training years ONLY (zero leakage!)
        doy_all = np.concatenate([
            dataset["years"][yr]["doy"].numpy()[:-1][strict_valid_by_yr[yr][:-1]]
            for yr in years
        ])
        Q265_all = np.concatenate([
            dataset["years"][yr]["Q_rapid_265_PW"].numpy()[:-1][strict_valid_by_yr[yr][:-1]]
            for yr in years
        ])
        ang = 2.0 * math.pi * doy_all / 365.25
        X_seas = np.stack([np.ones_like(ang), np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], axis=1)
        # Solve least squares for seasonal H_anom(doy) and Q265(doy)
        H_anom_flat = (H_all - H_mean[None, :, :]).reshape(len(doy_all), -1)
        coef_H, _, _, _ = np.linalg.lstsq(X_seas, H_anom_flat, rcond=None)
        coef_Q, _, _, _ = np.linalg.lstsq(X_seas, Q265_all, rcond=None)

        stats = {
            "H_mean": H_mean.astype(np.float32),
            "H3_mean": H3_mean.astype(np.float32),
            "SST_mean": SST_mean.astype(np.float32),
            "ET_mean": ET_mean.astype(np.float32),
            "H_scale": float(max(_wstd(H_all - H_mean[None]), 1e6)),
            "H3_scale": float(max(_wstd(H3_all - H3_mean[None]), 1e6)),
            "SST_scale": float(max(_wstd(SST_all - SST_mean[None]), 1e-2)),
            "ET_scale": float(max(_wstd(ET_all - ET_mean[None]), 1e-3)),
            "TF_scale": float(max(_wstd(TF_all), 1.0)),
            "FB_scale": float(max(_wstd(FB_all), 1.0)),
            "dH_int_rms_J_m2": float(_wstd(dH_all)),
            "depth_norm": np.where(wet, Depth / max(float(Depth[wet].max()), 1.0), 0.0).astype(np.float32),
            "seas_coef_H": coef_H.reshape(5, H_c, W_c).astype(np.float32),
            "seas_coef_Q": coef_Q.astype(np.float64),
        }

    # Build contiguous valid segments within each year (zero cross-year inputs or targets!)
    segments: List[Dict[str, object]] = []
    for yr in years:
        sh = dataset["years"][yr]
        valid = strict_valid_by_yr[yr]
        N = len(valid)
        idx = 0
        while idx < N - 1:
            if not valid[idx]:
                idx += 1
                continue
            end = idx
            while end < N - 1 and valid[end]:
                end += 1
            # Transitions [idx .. end-1] connect states [idx .. end] (length L+1 snapshots, L transitions)
            L = end - idx
            if L >= 1:
                sl_s = slice(idx, end + 1)
                sl_t = slice(idx, end)
                H_an = ((sh["H"].numpy()[sl_s] - stats["H_mean"][None]) / stats["H_scale"]) * wet[None]
                H3_an = ((sh["H_upper300"].numpy()[sl_s] - stats["H3_mean"][None]) / stats["H3_scale"]) * wet[None]
                SST_an = ((sh["SST"].numpy()[sl_s] - stats["SST_mean"][None]) / stats["SST_scale"]) * wet[None]
                ET_an = ((sh["ETAN"].numpy()[sl_s] - stats["ET_mean"][None]) / stats["ET_scale"]) * wet[None]
                state_norm = np.stack([H_an, H3_an, SST_an, ET_an], axis=1).astype(np.float32)  # [L+1, 4, H, W]

                tf_raw = sh["TFLUX"].numpy()[sl_t].astype(np.float32)
                fb_raw = sh["F_open_bdry"].numpy()[sl_t].astype(np.float32)
                # Exact normalized forcing increment dH_ext_norm = dt * (TFLUX + F_bdry) / H_scale
                dH_ext_norm = (DT_DAY * (tf_raw + fb_raw) / stats["H_scale"]) * wet[None]
                tf_norm = (tf_raw / stats["TF_scale"]) * wet[None]
                fb_norm = (fb_raw / stats["FB_scale"]) * wet[None]

                segments.append({
                    "year": yr,
                    "L": L,
                    "dates": list(sh["dates"][idx : end + 1]),
                    "doy": sh["doy"].numpy()[sl_s].astype(np.int32),
                    "state_norm": torch.from_numpy(state_norm),                   # [L+1, 4, H, W]
                    "dH_ext_norm": torch.from_numpy(dH_ext_norm.astype(np.float32)),  # [L, H, W]
                    "tf_norm": torch.from_numpy(tf_norm.astype(np.float32)),      # [L, H, W]
                    "fb_norm": torch.from_numpy(fb_norm.astype(np.float32)),      # [L, H, W]
                    "Q_rapid_265_PW": sh["Q_rapid_265_PW"].numpy()[sl_t].astype(np.float64),  # [L]
                })
            idx = end + 1

    manifest = {
        "years": [int(y) for y in years],
        "n_segments": len(segments),
        "n_transitions": int(sum(s["L"] for s in segments)),
        "input_date_min": min(s["dates"][0] for s in segments) if segments else None,
        "input_date_max": max(s["dates"][-2] for s in segments) if segments else None,
        "target_date_min": min(s["dates"][1] for s in segments) if segments else None,
        "target_date_max": max(s["dates"][-1] for s in segments) if segments else None,
        "segments": [
            {
                "year": int(s["year"]),
                "n_transitions": int(s["L"]),
                "input_start": s["dates"][0],
                "input_end": s["dates"][-2],
                "target_start": s["dates"][1],
                "target_end": s["dates"][-1],
            }
            for s in segments
        ],
    }
    return {"segments": segments, "years": years, "manifest": manifest}, stats


def _assemble_step_input(
    state_norm: torch.Tensor,  # [B, 4, H, W]
    tf_norm: torch.Tensor,     # [B, 1, H, W]
    fb_norm: torch.Tensor,     # [B, 1, H, W]
    doy_rad: torch.Tensor,     # [B, 1, 1, 1]
    depth_norm: torch.Tensor,  # [1, 1, H, W]
) -> torch.Tensor:
    B, _, H, W = state_norm.shape
    sin_c = torch.sin(doy_rad).expand(B, 1, H, W)
    cos_c = torch.cos(doy_rad).expand(B, 1, H, W)
    dep_c = depth_norm.expand(B, 1, H, W)
    return torch.cat([state_norm, tf_norm, fb_norm, sin_c, cos_c, dep_c], dim=1)  # 9 channels


def _step_model_autoregressive(
    model: RegionalOceanHeatModel,
    state_cur: torch.Tensor,   # [B, 4, H, W]
    dH_ext_t: torch.Tensor,    # [B, 1, H, W]
    tf_t: torch.Tensor,        # [B, 1, H, W]
    fb_t: torch.Tensor,        # [B, 1, H, W]
    doy_rad_t: torch.Tensor,   # [B, 1, 1, 1]
    depth_norm: torch.Tensor,  # [1, 1, H, W]
    return_aux: bool = False,
):
    x_in = _assemble_step_input(state_cur, tf_t, fb_t, doy_rad_t, depth_norm)
    h_base = state_cur[:, 0:1] + dH_ext_t
    if return_aux:
        h_next, j_final, aux = model(x_in, h_base, return_aux=True)
        aux_next = state_cur[:, 1:] + aux["aux_delta"]
        state_next = torch.cat([h_next, aux_next], dim=1)
        return state_next, j_final, aux
    h_next, j_final, aux_delta = model(x_in, h_base, return_aux=False)
    state_next = torch.cat([h_next, state_cur[:, 1:] + aux_delta], dim=1)
    return state_next, j_final


@torch.no_grad()
def evaluate_ecco_suite(
    model: Optional[RegionalOceanHeatModel],
    split: Dict[str, object],
    stats: Dict[str, np.ndarray],
    mesh: ConservativeMesh,
    meta: Dict[str, object],
    grid: Dict[str, torch.Tensor],
    device: torch.device,
    baseline_kind: Optional[str] = None,
) -> Dict[str, object]:
    """Evaluate closed-loop 1d/5d/15d/30d heat-content RMSE & 26.5N RAPID-MOCHA PW transport + continental test."""
    if model is not None:
        model.eval()
    H_c, W_c = mesh.grid_shape
    wet_2d = (mesh.w > 0).view(H_c, W_c).to(device)
    w_2d = mesh.w.view(1, 1, H_c, W_c).to(device)
    depth_norm = torch.from_numpy(stats["depth_norm"]).to(device).view(1, 1, H_c, W_c)
    H_scale = float(stats["H_scale"])
    total_area_m2 = float(meta["total_area_m2"])
    # Conversion factor: normalized conservative flux J_norm -> physical Watts -> Petawatts (PW):
    #   div_B(J_norm) = (1/w_i) * div_edge(J_norm), where w_i = rA_i / A_tot.
    #   Physical change dH_i [J/m^2] = H_scale * div_B(J_norm)_i = (H_scale * A_tot / rA_i) * div_edge(J_norm)_i.
    #   Comparing with (DT_DAY / rA_i) * div_edge(F_W)_i => F_W = J_norm * (H_scale * A_tot / DT_DAY)!
    jnorm_to_pw = (H_scale * total_area_m2 / DT_DAY) * 1e-15

    sec_eids = torch.tensor(meta["section_edge_ids"], dtype=torch.long, device=device)
    sec_signs = torch.tensor(meta["section_edge_signs"], dtype=torch.float32, device=device)
    north_mask = torch.tensor(meta["north_mask_flat"], dtype=torch.bool, device=device).view(1, 1, H_c, W_c)
    rA_2d = grid["rA"].to(device=device, dtype=torch.float32).view(1, 1, H_c, W_c)
    seas_H = torch.from_numpy(stats["seas_coef_H"]).to(device)  # [5, H, W]
    seas_Q = stats["seas_coef_Q"]

    # Per-connected-component masks to measure strict per-basin heat conservation (zero cross-basin cancellation!)
    comp_lbl = grid["comp_label"].to(device=device)
    comp_ids = [int(c.item()) for c in torch.unique(comp_lbl) if int(c.item()) > 0]
    comp_masks = torch.stack([(comp_lbl == cid).to(torch.float32) for cid in comp_ids], dim=0).unsqueeze(1)  # [C, 1, H, W]
    comp_weights = (comp_masks * w_2d).sum(dim=(-2, -1)).clamp_min(1e-30)  # [C, 1]

    leads = [1, 5, 15, 30]
    lead_h_mse: Dict[int, List[float]] = {k: [] for k in leads}
    lead_h_ref2: Dict[int, List[float]] = {k: [] for k in leads}
    lead_q_pred_flux: Dict[int, List[float]] = {k: [] for k in leads}
    lead_q_pred_stor: Dict[int, List[float]] = {k: [] for k in leads}
    lead_q_true: Dict[int, List[float]] = {k: [] for k in leads}
    lead_start_dates: Dict[int, List[str]] = {k: [] for k in leads}
    lead_end_dates: Dict[int, List[str]] = {k: [] for k in leads}
    flux_vs_stor_diffs: List[float] = []
    basin_mass_drifts: List[float] = []
    global_mass_drifts: List[float] = []

    # Stride evaluation starts cleanly by 3 days starting at index 1 in every contiguous segment
    # so causal lag-1 transport persistence Q(t0 - 1) is strictly well-defined with ZERO day-1 lookahead!
    for seg in split["segments"]:
        L = int(seg["L"])
        s_all = seg["state_norm"].to(device)        # [L+1, 4, H, W]
        ext_all = seg["dH_ext_norm"].to(device)     # [L, H, W]
        tf_all = seg["tf_norm"].to(device)          # [L, H, W]
        fb_all = seg["fb_norm"].to(device)          # [L, H, W]
        doy_all = seg["doy"]
        seg_dates = seg["dates"]
        q_true_all = seg["Q_rapid_265_PW"]          # [L]

        starts = list(range(1, L, 3))
        if not starts:
            continue
        for t0 in starts:
            max_k = min(30, L - t0)
            st_cur = s_all[t0 : t0 + 1]  # [1, 4, H, W]
            q_flux_cum = 0.0
            q_stor_cum = 0.0
            q_true_cum = 0.0
            for k in range(1, max_k + 1):
                t = t0 + k - 1
                dH_ext_t = ext_all[t : t + 1].unsqueeze(1)
                tf_t = tf_all[t : t + 1].unsqueeze(1)
                fb_t = fb_all[t : t + 1].unsqueeze(1)
                doy_rad = torch.tensor(2.0 * math.pi * float(doy_all[t]) / 365.25, device=device).view(1, 1, 1, 1)
                h_prev = st_cur[:, 0:1]

                if model is not None:
                    st_next, j_final = _step_model_autoregressive(model, st_cur, dH_ext_t, tf_t, fb_t, doy_rad, depth_norm)
                elif baseline_kind == "zero_transport":
                    st_next = st_cur.clone()
                    st_next[:, 0:1] = h_prev + dH_ext_t
                    j_final = torch.zeros(1, mesh.n_e, device=device)
                elif baseline_kind == "persistence":
                    st_next = st_cur.clone()
                    j_final = None
                elif baseline_kind == "climatology":
                    ang_n = 2.0 * math.pi * float(doy_all[t + 1]) / 365.25
                    v_s = torch.tensor([1.0, math.sin(ang_n), math.cos(ang_n), math.sin(2 * ang_n), math.cos(2 * ang_n)],
                                       device=device, dtype=torch.float32)
                    h_clim = torch.einsum("c,chw->hw", v_s, seas_H).view(1, 1, H_c, W_c) / H_scale
                    st_next = st_cur.clone()
                    st_next[:, 0:1] = h_clim * wet_2d
                    j_final = None
                else:
                    raise ValueError(f"Unknown baseline_kind: {baseline_kind}")

                # Exact per-component AND global heat conservation check relative to H_base = h_prev + dH_ext_t
                h_base = h_prev + dH_ext_t
                diff_base = st_next[:, 0:1] - h_base
                comp_drift_loc = ((comp_masks * w_2d * diff_base).sum(dim=(-2, -1)).abs() / comp_weights).max()
                glob_drift = (w_2d * diff_base).sum().abs()
                basin_mass_drifts.append(float(comp_drift_loc.item()) * H_scale * 1e-9)  # max_C GJ/m^2
                global_mass_drifts.append(float(glob_drift.item()) * H_scale * 1e-9)     # global GJ/m^2

                # Storage-inferred 26.5N transport (PW) from regional budget north of 26.5N:
                #   Q_stor = sum_{i in North_Atl} rA_i * ((H_next - H_prev - dH_ext) / DT_DAY) * 1e-15
                dH_int_phys = diff_base * H_scale  # J/m^2
                q_stor_day = float((rA_2d * dH_int_phys * north_mask).sum().item() / DT_DAY * 1e-15)

                if j_final is not None:
                    q_flux_day = float((j_final[0, sec_eids] * sec_signs).sum().item() * jnorm_to_pw)
                    flux_vs_stor_diffs.append(abs(q_flux_day - q_stor_day))
                elif baseline_kind == "climatology":
                    ang_c = 2.0 * math.pi * float(doy_all[t]) / 365.25
                    q_flux_day = float(np.dot([1.0, math.sin(ang_c), math.cos(ang_c), math.sin(2 * ang_c), math.cos(2 * ang_c)], seas_Q))
                elif baseline_kind == "persistence":
                    q_flux_day = float(q_true_all[t0 - 1])
                else:
                    q_flux_day = q_stor_day

                q_flux_cum += q_flux_day
                q_stor_cum += q_stor_day
                q_true_cum += float(q_true_all[t])
                st_cur = st_next

                if k in leads:
                    h_tgt = s_all[t0 + k : t0 + k + 1, 0:1]
                    diff_gj = (st_cur[:, 0:1] - h_tgt) * (H_scale * 1e-9)  # GJ/m^2
                    ref_gj = h_tgt * (H_scale * 1e-9)
                    lead_h_mse[k].append(float((w_2d * diff_gj.square()).sum().item()))
                    lead_h_ref2[k].append(float((w_2d * ref_gj.square()).sum().item()))
                    lead_q_pred_flux[k].append(q_flux_cum / float(k))
                    lead_q_pred_stor[k].append(q_stor_cum / float(k))
                    lead_q_true[k].append(q_true_cum / float(k))
                    lead_start_dates[k].append(seg_dates[t0])
                    lead_end_dates[k].append(seg_dates[t0 + k])

    def _q_metrics(pred_list: List[float], true_list: List[float]) -> Dict[str, Optional[float]]:
        p_a = np.asarray(pred_list, dtype=np.float64)
        t_a = np.asarray(true_list, dtype=np.float64)
        if len(p_a) == 0:
            return {"bias_PW": None, "rmse_PW": None, "corr": None}
        err = p_a - t_a
        corr: Optional[float] = (
            float(np.corrcoef(p_a, t_a)[0, 1]) if (np.std(p_a) > 1e-12 and np.std(t_a) > 1e-12) else None
        )
        return {
            "bias_PW": float(np.mean(err)),
            "rmse_PW": float(np.sqrt(np.mean(err ** 2))),
            "mae_PW": float(np.mean(np.abs(err))),
            "corr": corr,
            "true_mean_PW": float(np.mean(t_a)),
            "pred_mean_PW": float(np.mean(p_a)),
        }

    horizons = {}
    for k in leads:
        if lead_h_mse[k]:
            rmse_gj = float(math.sqrt(np.mean(lead_h_mse[k])))
            rel_l2 = float(math.sqrt(np.mean(lead_h_mse[k]) / max(np.mean(lead_h_ref2[k]), 1e-12)))
            horizons[f"{k}d"] = {
                "n_windows": len(lead_h_mse[k]),
                "first_start_date": lead_start_dates[k][0],
                "last_start_date": lead_start_dates[k][-1],
                "last_target_date": lead_end_dates[k][-1],
                "H_rmse_GJ_m2": rmse_gj,
                "H_rel_l2": rel_l2,
                "Q265_flux": _q_metrics(lead_q_pred_flux[k], lead_q_true[k]),
                "Q265_storage": _q_metrics(lead_q_pred_stor[k], lead_q_true[k]),
            }

    out: Dict[str, object] = {
        "horizons": horizons,
        "basin_conservation_max_drift_GJ_m2": float(max(basin_mass_drifts)) if basin_mass_drifts else 0.0,
        "global_conservation_max_drift_GJ_m2": float(max(global_mass_drifts)) if global_mass_drifts else 0.0,
        "n_wet_components": len(comp_ids),
        "flux_vs_storage_max_diff_PW": float(max(flux_vs_stor_diffs)) if flux_vs_stor_diffs else None,
    }

    # Real-Earth Continental-Barrier Reconciliation-Operator Locality Test (Intervention A):
    # Perturb raw_delta by +1.0 GJ/m^2 strictly inside the 263-cell Eastern Pacific connected component
    # (wet & ~atl_mask & XC < -85W & YC < 35N, excluding Arctic channels) and measure spurious heat leakage
    # inside the North Atlantic (atl_mask)!
    if model is not None:
        atl_2d = grid["atl_mask"].to(device=device, dtype=torch.bool)
        xc_2d = grid["XC"].to(device=device, dtype=torch.float32)
        yc_2d = grid["YC"].to(device=device, dtype=torch.float32)
        pac_2d = wet_2d & (~atl_2d) & (xc_2d < -85.0) & (yc_2d < 35.0)
        seg0 = split["segments"][0]
        st0 = seg0["state_norm"][:4].to(device)
        ext0 = seg0["dH_ext_norm"][:4].unsqueeze(1).to(device)
        tf0 = seg0["tf_norm"][:4].unsqueeze(1).to(device)
        fb0 = seg0["fb_norm"][:4].unsqueeze(1).to(device)
        doy0 = torch.tensor([2.0 * math.pi * float(d) / 365.25 for d in seg0["doy"][:4]], device=device).view(-1, 1, 1, 1)
        x_in = _assemble_step_input(st0, tf0, fb0, doy0, depth_norm)
        h_base = st0[:, 0:1] + ext0
        wet_f = wet_2d.float().view(1, 1, H_c, W_c)
        h_feat, raw_delta, _ = model.trunk(x_in, wet_f)
        h0_out, _, _ = model.reconcile_from_features(h_base, h_feat, raw_delta)

        bump_norm = (1e9 / H_scale) * pac_2d.float().view(1, 1, H_c, W_c)  # +1.0 GJ/m^2 in Eastern Pacific ONLY!
        h1_out, _, _ = model.reconcile_from_features(h_base, h_feat, raw_delta + bump_norm)
        diff_gj = (h1_out - h0_out) * (H_scale * 1e-9)  # GJ/m^2
        atl_diff = diff_gj[:, 0, atl_2d]

        # Intra-Atlantic Long-Range Locality Test (>3,300 km):
        # Perturb +1.0 GJ/m^2 strictly in Tropical Atlantic (<22N) -> measure leak in Subpolar Atlantic (>52N)!
        trop_2d = atl_2d & (yc_2d < 22.0)
        subp_2d = atl_2d & (yc_2d > 52.0)
        bump_trop = (1e9 / H_scale) * trop_2d.float().view(1, 1, H_c, W_c)
        h2_out, _, _ = model.reconcile_from_features(h_base, h_feat, raw_delta + bump_trop)
        subp_diff = ((h2_out - h0_out) * (H_scale * 1e-9))[:, 0, subp_2d]

        out["continental_barrier_test"] = {
            "pacific_bump_GJ_m2": 1.0,
            "n_pacific_cells": int(pac_2d.sum().item()),
            "n_atlantic_cells": int(atl_2d.sum().item()),
            "atlantic_leak_max_GJ_m2": float(atl_diff.abs().max().item()) if atl_diff.numel() else 0.0,
            "atlantic_leak_rms_GJ_m2": float(atl_diff.square().mean().sqrt().item()) if atl_diff.numel() else 0.0,
            "intra_atl_trop_to_subpolar_max_GJ_m2": float(subp_diff.abs().max().item()) if subp_diff.numel() else 0.0,
            "intra_atl_trop_to_subpolar_rms_GJ_m2": float(subp_diff.square().mean().sqrt().item()) if subp_diff.numel() else 0.0,
        }
    return out


def profile_ecco_latency(
    model: RegionalOceanHeatModel,
    split: Dict[str, object],
    stats: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, object]:
    """Checkpoint-matched eval() latency on real held-out 2017 North Atlantic states."""
    model.eval()
    H_c, W_c = model.H, model.W
    depth_norm = torch.from_numpy(stats["depth_norm"]).to(device).view(1, 1, H_c, W_c)
    seg0 = split["segments"][0]
    prof: Dict[str, object] = {}
    for bs in (1, 16):
        reps = int(math.ceil(bs / float(max(1, min(16, seg0["L"])))))
        st = seg0["state_norm"][:min(16, seg0["L"])].repeat(reps, 1, 1, 1)[:bs].to(device)
        ext = seg0["dH_ext_norm"][:min(16, seg0["L"])].repeat(reps, 1, 1)[:bs].unsqueeze(1).to(device)
        tf = seg0["tf_norm"][:min(16, seg0["L"])].repeat(reps, 1, 1)[:bs].unsqueeze(1).to(device)
        fb = seg0["fb_norm"][:min(16, seg0["L"])].repeat(reps, 1, 1)[:bs].unsqueeze(1).to(device)
        doy = torch.zeros(bs, 1, 1, 1, device=device)
        x_in = _assemble_step_input(st, tf, fb, doy, depth_norm)
        h_base = st[:, 0:1] + ext

        with torch.no_grad():
            for _ in range(5):
                _ = model(x_in, h_base)
            torch.cuda.synchronize()
            inf_ms = []
            for _ in range(25):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = model(x_in, h_base)
                e1.record()
                torch.cuda.synchronize()
                inf_ms.append(float(e0.elapsed_time(e1)))
            pcg_stats = getattr(model.mesh, "_last_pcg_stats", None)

        for _ in range(3):
            out = model(x_in, h_base)
            loss = out[0].square().mean()
            loss.backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        fwd_ms, bwd_ms = [], []
        for _ in range(20):
            e0, e1, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            out = model(x_in, h_base)
            e1.record()
            loss = out[0].square().mean()
            loss.backward()
            e2.record()
            torch.cuda.synchronize()
            model.zero_grad(set_to_none=True)
            fwd_ms.append(float(e0.elapsed_time(e1)))
            bwd_ms.append(float(e1.elapsed_time(e2)))

        entry = {
            "fwd_inf_p50_ms": float(np.median(inf_ms)),
            "fwd_inf_p95_ms": float(np.percentile(inf_ms, 95)),
            "fwd_p50_ms": float(np.median(fwd_ms)),
            "bwd_p50_ms": float(np.median(bwd_ms)),
            "total_p50_ms": float(np.median(np.array(fwd_ms) + np.array(bwd_ms))),
            "peak_vram_mb": float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)),
        }
        if pcg_stats is not None:
            entry["pcg_stats"] = dict(pcg_stats)
        prof[f"b{bs}"] = entry
    return prof


def train_single_ecco_model(
    mode: str,
    train_split: Dict[str, object],
    val_split: Dict[str, object],
    stats: Dict[str, np.ndarray],
    mesh: ConservativeMesh,
    meta: Dict[str, object],
    grid: Dict[str, torch.Tensor],
    seed: int = 42,
    feat_dim: int = 64,
    epochs_1step: int = 35,
    epochs_multi: int = 15,
    rollout_k: int = 5,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    k_passes: int = 1,
    subspace_rank: int = 6,
    lsfc_alpha: float = 0.85,
    v61_solve_fp64: bool = False,
    aux_likelihood_w: float = 0.25,
    aux_multi_w: float = 0.0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[RegionalOceanHeatModel, Dict[str, object]]:
    """Train one ECCO v4r4 comparator under 100% matched data, optimizer, loss, and unified val selection."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    H_c, W_c = mesh.grid_shape
    model = RegionalOceanHeatModel(
        in_ch=9, mesh=mesh, reconcile_mode=mode, feat_dim=feat_dim, aux_out_ch=3,
        patch_size=4, patch_stride=2, subspace_rank=subspace_rank, k_passes=k_passes,
        lsfc_alpha=lsfc_alpha, sweep_mode="schwarz", v61_solve_fp64=v61_solve_fp64,
        fast_shared_edge=True,
    ).to(device)
    model.sync_mesh_device(device, torch.float32)

    w_2d = mesh.w.view(1, 1, H_c, W_c).to(device)
    depth_norm = torch.from_numpy(stats["depth_norm"]).to(device).view(1, 1, H_c, W_c)

    def _state_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        # Weight primary conservative heat content H (ch 0) at 1.0, auxiliary state [H300, SST, ETAN] at 0.25 each
        l_h = (w_2d * (pred[:, 0:1] - tgt[:, 0:1]).square()).sum(dim=(-2, -1)).sqrt().mean()
        l_aux = (w_2d * (pred[:, 1:] - tgt[:, 1:]).square()).sum(dim=(-2, -1)).sqrt().mean()
        return l_h + 0.35 * l_aux

    def _h_only_loss(h_pred: torch.Tensor, h_tgt: torch.Tensor) -> torch.Tensor:
        return (w_2d * (h_pred - h_tgt).square()).sum(dim=(-2, -1)).sqrt().mean()

    # Pre-index valid 1-step and k-step windows from Train segments (keeping everything on GPU — tiny ~120 MB!)
    segs_gpu = []
    for seg in train_split["segments"]:
        segs_gpu.append({
            "L": int(seg["L"]),
            "state": seg["state_norm"].to(device),
            "ext": seg["dH_ext_norm"].to(device),
            "tf": seg["tf_norm"].to(device),
            "fb": seg["fb_norm"].to(device),
            "doy_rad": torch.tensor(2.0 * math.pi * seg["doy"] / 365.25, dtype=torch.float32, device=device),
        })

    pairs_1 = [(si, t) for si, sg in enumerate(segs_gpu) for t in range(sg["L"])]
    pairs_k = [(si, t) for si, sg in enumerate(segs_gpu) for t in range(sg["L"] - rollout_k + 1)]

    total_epochs = epochs_1step + epochs_multi
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=1e-5)

    best_val = float("inf")
    best_epoch = 0
    selected_phase = "1step"
    best_state = None
    val_history: List[Dict[str, object]] = []
    t_start = time.time()

    for ep in range(1, total_epochs + 1):
        model.train()
        is_multi = ep > epochs_1step
        pairs = pairs_k if is_multi else pairs_1
        perm = np.random.permutation(len(pairs))
        bs_use = max(4, batch_size // 2) if is_multi else batch_size
        ep_loss = 0.0
        n_batches = 0

        for start in range(0, len(pairs), bs_use):
            idxs = perm[start : start + bs_use]
            opt.zero_grad(set_to_none=True)
            B_cur = len(idxs)

            if not is_multi:
                st0 = torch.stack([segs_gpu[pairs[j][0]]["state"][pairs[j][1]] for j in idxs], dim=0)
                st1 = torch.stack([segs_gpu[pairs[j][0]]["state"][pairs[j][1] + 1] for j in idxs], dim=0)
                ext0 = torch.stack([segs_gpu[pairs[j][0]]["ext"][pairs[j][1]] for j in idxs], dim=0).unsqueeze(1)
                tf0 = torch.stack([segs_gpu[pairs[j][0]]["tf"][pairs[j][1]] for j in idxs], dim=0).unsqueeze(1)
                fb0 = torch.stack([segs_gpu[pairs[j][0]]["fb"][pairs[j][1]] for j in idxs], dim=0).unsqueeze(1)
                dr0 = torch.stack([segs_gpu[pairs[j][0]]["doy_rad"][pairs[j][1]] for j in idxs], dim=0).view(B_cur, 1, 1, 1)
                if aux_likelihood_w > 0.0:
                    pred, _, aux = _step_model_autoregressive(model, st0, ext0, tf0, fb0, dr0, depth_norm, return_aux=True)
                    loss = _state_loss(pred, st1)
                    if "h_raw_norm" in aux:
                        loss = loss + aux_likelihood_w * _h_only_loss(aux["h_raw_norm"], st1[:, 0:1])
                    if "h_prior_norm" in aux:
                        loss = loss + (0.4 * aux_likelihood_w) * _h_only_loss(aux["h_prior_norm"], st1[:, 0:1])
                else:
                    pred, _ = _step_model_autoregressive(model, st0, ext0, tf0, fb0, dr0, depth_norm, return_aux=False)
                    loss = _state_loss(pred, st1)
            else:
                st_cur = torch.stack([segs_gpu[pairs[j][0]]["state"][pairs[j][1]] for j in idxs], dim=0)
                loss = torch.zeros((), device=device)
                for sk in range(rollout_k):
                    st_tgt = torch.stack([segs_gpu[pairs[j][0]]["state"][pairs[j][1] + sk + 1] for j in idxs], dim=0)
                    ext_k = torch.stack([segs_gpu[pairs[j][0]]["ext"][pairs[j][1] + sk] for j in idxs], dim=0).unsqueeze(1)
                    tf_k = torch.stack([segs_gpu[pairs[j][0]]["tf"][pairs[j][1] + sk] for j in idxs], dim=0).unsqueeze(1)
                    fb_k = torch.stack([segs_gpu[pairs[j][0]]["fb"][pairs[j][1] + sk] for j in idxs], dim=0).unsqueeze(1)
                    dr_k = torch.stack([segs_gpu[pairs[j][0]]["doy_rad"][pairs[j][1] + sk] for j in idxs], dim=0).view(B_cur, 1, 1, 1)
                    if aux_multi_w > 0.0:
                        st_cur, _, aux = _step_model_autoregressive(model, st_cur, ext_k, tf_k, fb_k, dr_k, depth_norm, return_aux=True)
                        sl = _state_loss(st_cur, st_tgt)
                        if "h_raw_norm" in aux:
                            sl = sl + aux_multi_w * _h_only_loss(aux["h_raw_norm"], st_tgt[:, 0:1])
                        if "h_prior_norm" in aux:
                            sl = sl + (0.4 * aux_multi_w) * _h_only_loss(aux["h_prior_norm"], st_tgt[:, 0:1])
                        loss = loss + sl
                    else:
                        st_cur, _ = _step_model_autoregressive(model, st_cur, ext_k, tf_k, fb_k, dr_k, depth_norm, return_aux=False)
                        loss = loss + _state_loss(st_cur, st_tgt)
                loss = loss / float(rollout_k)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()

        # Unified multi-horizon validation score across BOTH phases (Val year 2016 ONLY!)
        if (ep % 5 == 0) or (is_multi and ep % 3 == 0) or (ep == total_epochs):
            val_ev = evaluate_ecco_suite(model, val_split, stats, mesh, meta, grid, device)
            h_v = val_ev["horizons"]
            v1 = h_v["1d"]["H_rel_l2"]
            v5 = h_v["5d"]["H_rel_l2"]
            v15 = h_v["15d"]["H_rel_l2"]
            score = 0.2 * v1 + 0.3 * v5 + 0.5 * v15
            phase_str = "multi" if is_multi else "1step"
            val_history.append({"ep": ep, "phase": phase_str, "tr": ep_loss / max(1, n_batches), "v1d": v1, "v5d": v5, "v15d": v15, "score": score})
            if score < best_val:
                best_val = score
                best_epoch = ep
                selected_phase = phase_str
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [ECCO {mode:13s}] ep {ep:2d}/{total_epochs} ({phase_str}) tr={ep_loss/max(1,n_batches):.4f} "
                  f"v1d={v1:.4f} v5d={v5:.4f} v15d={v15:.4f} score={score:.4f} (best=ep{best_epoch}) "
                  f"elapsed={time.time()-t_start:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "best_val_score": float(best_val),
        "best_epoch": int(best_epoch),
        "selected_phase": selected_phase,
        "val_history": val_history,
        "train_wall_sec": float(time.time() - t_start),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--modes", type=str, default="unconstrained,mean_fix,probconserv,direct_fv_fct,lsfc_fixed,lsfc_learned")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--feat-dim", type=int, default=64)
    p.add_argument("--epochs-1step", type=int, default=35)
    p.add_argument("--epochs-multi", type=int, default=15)
    p.add_argument("--rollout-k", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--k-passes", type=int, default=1)
    p.add_argument("--subspace-rank", type=int, default=6)
    p.add_argument("--lsfc-alpha", type=float, default=0.85)
    p.add_argument("--v61-fp64", action="store_true")
    p.add_argument("--aux-likelihood-w", type=float, default=0.25)
    p.add_argument("--aux-multi-w", type=float, default=0.0)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--eval-baselines", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = torch.load(args.data_path, map_location="cpu", weights_only=False)
    grid = dataset["grid"]
    mesh, meta = build_natl_ecco_mesh(
        rA_2d=grid["rA"].numpy(),
        wet_mask_2d=grid["wet"].numpy(),
        lat_2d=grid["YC"].numpy(),
        lon_2d=grid["XC"].numpy(),
        target_section_lat_deg=26.5,
        basin_mask_2d=grid["atl_mask"].numpy(),
        dyG_w_2d=grid["dyG_w"].numpy(),
        dxC_w_2d=grid["dxC_w"].numpy(),
        dxG_s_2d=grid["dxG_s"].numpy(),
        dyC_s_2d=grid["dyC_s"].numpy(),
        dtype=torch.float32,
    )
    print(f"[ECCO MESH] wet={meta['n_wet_cells']} atl={meta['n_basin_cells']} edges={meta['n_active_edges']} "
          f"26.5N_edges={len(meta['section_edge_ids'])} mean_lat={meta['section_mean_lat_deg']:.2f}N", flush=True)

    cfg = dataset["config"]
    train_split, stats = _build_split_tensors(dataset, cfg["train_years"], stats=None)
    val_split, _ = _build_split_tensors(dataset, cfg["val_years"], stats=stats)
    test_split, _ = _build_split_tensors(dataset, cfg["test_years"], stats=stats)
    print(f"[ECCO SPLITS] train_segs={len(train_split['segments'])} ({sum(s['L'] for s in train_split['segments'])}d) | "
          f"val_segs={len(val_split['segments'])} ({sum(s['L'] for s in val_split['segments'])}d) | "
          f"test_segs={len(test_split['segments'])} ({sum(s['L'] for s in test_split['segments'])}d)", flush=True)

    split_manifest = {
        "train": train_split["manifest"],
        "val": val_split["manifest"],
        "test": test_split["manifest"],
    }

    if args.eval_baselines:
        base_res = {"split_manifest": split_manifest}
        for bk in ("zero_transport", "persistence", "climatology"):
            base_res[bk] = evaluate_ecco_suite(None, test_split, stats, mesh, meta, grid, device, baseline_kind=bk)
        (out_dir / "ecco_baselines_2017.json").write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        for bk in ("zero_transport", "persistence", "climatology"):
            br = base_res[bk]
            h1, h5, h15, h30 = br["horizons"]["1d"], br["horizons"]["5d"], br["horizons"]["15d"], br["horizons"]["30d"]
            print(f"  [BASELINE {bk:14s}] H_RMSE(GJ/m2): 1d={h1['H_rmse_GJ_m2']:.3f} 5d={h5['H_rmse_GJ_m2']:.3f} "
                  f"15d={h15['H_rmse_GJ_m2']:.3f} 30d={h30['H_rmse_GJ_m2']:.3f} | "
                  f"Q265_RMSE(PW): 1d={h1['Q265_flux']['rmse_PW']:.3f} 30d={h30['Q265_flux']['rmse_PW']:.3f}", flush=True)

    repo_root = Path(__file__).resolve().parent.parent
    h_all = hashlib.sha256()
    for rel in ("core_no/subspace_flux.py", "core_no/models_earth.py", "earth_bench/ecco_natl.py"):
        fp = repo_root / rel
        if fp.exists():
            h_all.update(fp.read_bytes())
    code_sha = h_all.hexdigest()[:16]

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        suffix = f"_{args.tag}" if args.tag else ""
        res_path = out_dir / f"res_ecco_{mode}{suffix}_s{args.seed}.json"
        if args.skip_existing and res_path.exists():
            print(f"[SKIP] {res_path}", flush=True)
            continue
        print(f"\n================ ECCO TRAIN & EVAL: {mode} (seed={args.seed}) ================", flush=True)
        model, tr_info = train_single_ecco_model(
            mode=mode, train_split=train_split, val_split=val_split, stats=stats,
            mesh=mesh, meta=meta, grid=grid, seed=args.seed, feat_dim=args.feat_dim,
            epochs_1step=args.epochs_1step, epochs_multi=args.epochs_multi,
            rollout_k=args.rollout_k, batch_size=args.batch_size, k_passes=args.k_passes,
            subspace_rank=args.subspace_rank, lsfc_alpha=args.lsfc_alpha,
            v61_solve_fp64=args.v61_fp64, aux_likelihood_w=args.aux_likelihood_w,
            aux_multi_w=args.aux_multi_w, device=device,
        )
        test_ev = evaluate_ecco_suite(model, test_split, stats, mesh, meta, grid, device)
        prof_res = profile_ecco_latency(model, test_split, stats, device)
        ckpt_path = out_dir / f"ckpt_ecco_{mode}{suffix}_s{args.seed}.pt"
        torch.save(model.state_dict(), str(ckpt_path))
        ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        rec = {
            "mode": mode, "seed": args.seed, "feat_dim": args.feat_dim,
            "k_passes": args.k_passes, "subspace_rank": args.subspace_rank,
            "v61_solve_fp64": bool(args.v61_fp64), "code_sha": code_sha,
            "ckpt_sha256": ckpt_sha256,
            "split_manifest": split_manifest,
            "mesh_meta": {k: v for k, v in meta.items() if not isinstance(v, list)},
            "train_info": tr_info, "profile": prof_res, "eval_test_2017": test_ev,
        }
        res_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")

        hz = test_ev["horizons"]
        cb = test_ev["continental_barrier_test"]
        r30 = hz["30d"]["Q265_flux"]["corr"]
        r30_str = f"{r30:.3f}" if r30 is not None else "n/a"
        print(f"  [SUMMARY ECCO {mode:13s}] best=ep{tr_info['best_epoch']}({tr_info['selected_phase']}) "
              f"H_RMSE(GJ): 1d={hz['1d']['H_rmse_GJ_m2']:.3f} 5d={hz['5d']['H_rmse_GJ_m2']:.3f} "
              f"15d={hz['15d']['H_rmse_GJ_m2']:.3f} 30d={hz['30d']['H_rmse_GJ_m2']:.3f} | "
              f"Q265_PW(1d/30d): {hz['1d']['Q265_flux']['rmse_PW']:.3f}/{hz['30d']['Q265_flux']['rmse_PW']:.3f} "
              f"(r={r30_str}) | AtlLeak={cb['atlantic_leak_max_GJ_m2']:.2e} "
              f"b1={prof_res['b1']['fwd_inf_p50_ms']:.2f}ms", flush=True)


if __name__ == "__main__":
    main()
