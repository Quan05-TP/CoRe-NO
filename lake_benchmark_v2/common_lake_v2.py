"""GlobalLakeBench-13K v2: Strictly Symmetry-Invariant & Zero-Leakage Data/Eval Pipeline.

Fixes ALL data/feature/protocol flaws identified in the v5 ICML audit:
  1. REMOVES raw sin(lat), cos(lat), sin(lon), cos(lon), and hemisphere sign `hem` completely!
     Retains ONLY group-invariant physical observables:
       - |lat| / 90 and Coriolis |f| (strictly invariant to longitude shift & Z_2 hemisphere reflection!)
       - Hemisphere-aligned seasonal phase (sin_hem, cos_hem)
       - Enriched morphometry / optics / hydrology / salinity / ice + missingness masks
  2. Builds a clean symmetry-invariant Support Vector (static + forcing summary) for CoRe-NO's
     Regularized Mahalanobis Support Gate (Theorem 2).
  3. Preserves NCEP 2.5-deg weather cell_idx on every lake group for Cluster Bootstrap (Stage 5).
  4. Strictly read-only on /root/autodl-tmp/lake_long_20261125/ and caches in thermomix_unified_13k_20261129/.
"""
from __future__ import annotations
import datetime as dt
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
UNI_DIR = Path("/root/autodl-tmp/thermomix_unified_13k_20261129")
V2_DIR = Path("/root/autodl-tmp/core_no_lake_v2")
if (BIG_DIR / "libs").exists() and str(BIG_DIR / "libs") not in sys.path:
    sys.path.insert(0, str(BIG_DIR / "libs"))
if BIG_DIR.exists() and str(BIG_DIR) not in sys.path:
    sys.path.insert(0, str(BIG_DIR))

Z_SCALE_LOG = 8.0
Z_MAX_GRID = 500.0
U_DENOM = math.log1p(Z_MAX_GRID / Z_SCALE_LOG)

START_DAY = (dt.date(1950, 1, 1) - dt.date(1970, 1, 1)).days
N_DAYS_GRID = 27759

LAGS_64 = np.concatenate([
    np.rint(np.linspace(365, 35, 32)).astype(np.int32),
    np.arange(31, -1, -1, dtype=np.int32),
])


def depth_to_u(z: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.log1p(torch.clamp(z, min=0.0) / Z_SCALE_LOG) / U_DENOM, 0.0, 1.0)


def u_to_depth(u: torch.Tensor) -> torch.Tensor:
    return Z_SCALE_LOG * torch.expm1(u * U_DENOM)


def build_symmetry_invariant_static_tables(bench, sites, met) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """Build STRICTLY symmetry-invariant static tables:
      - st_inv_enr: 24-dim per-group vector (NO sin/cos(lat,lon), NO hem!).
        Adding 2 hemisphere-aligned seasonal phase dims per sample -> 26-dim static_inv!
      - st_inv_old: 10-dim legacy ablation vector (NO sin/cos(lat,lon), NO hem!).
    """
    site_cell = met["site_cell_idx"]
    cell_elev_baro = met["cell_elev_baro"]
    valid_sites = sites[sites["geo_valid"].astype(bool)].copy()
    valid_sites["cell_idx"] = site_cell[valid_sites["i"].values]
    grp_cell = valid_sites.groupby("group")["cell_idx"].first().to_dict()
    bench["cell_idx"] = bench["group"].map(grp_cell).astype(np.int32)
    bench["elev_baro"] = cell_elev_baro[bench["cell_idx"].values]

    # Strictly external depth H_eff_ext (NEVER derived from observed casts!)
    h_max = bench["max_depth_enr"].values.astype(np.float64)
    h_mean = bench["mean_depth_enr"].values.astype(np.float64)
    h_old_max = bench["max_h"].values.astype(np.float64)
    h_old_mean = bench["mean_h"].values.astype(np.float64)
    h_eff = np.where(
        np.isfinite(h_max) & (h_max > 0.5), h_max,
        np.where(np.isfinite(h_mean) & (h_mean > 0.3), np.clip(h_mean * 2.2, 2.0, 500.0), 12.0),
    )
    bench["h_eff_ext"] = np.clip(h_eff, 1.5, 1650.0).astype(np.float32)

    # STRICTLY SYMMETRY-INVARIANT LATITUDE REPRESENTATION ONLY!
    abs_lat = np.abs(bench["lat"].fillna(0.0).clip(-90.0, 90.0).values.astype(np.float32))
    abs_lat_norm = abs_lat / 90.0
    coriolis_norm = np.sin(np.radians(abs_lat)).astype(np.float32)  # proportional to |f| = 2*Omega*sin(|lat|)

    def f_log(col, lo, hi, scale):
        arr = bench[col].values.astype(np.float64)
        ok = np.isfinite(arr) & (arr >= lo)
        v = np.where(ok, np.log1p(np.clip(arr - lo, 0.0, hi)) / scale, 0.0)
        return v.astype(np.float32), ok.astype(np.float32)

    md_v, md_m = f_log("mean_depth_enr", 0.0, 500.0, 3.0)
    ar_v, ar_m = f_log("area_enr_km2", 0.0, 1e6, 5.0)
    mx_v, mx_m = f_log("max_depth_enr", 0.0, 2000.0, 4.0)
    cd_v, cd_m = f_log("conductance_enr_uscm", 0.0, 2e5, 6.0)
    ws_v, ws_m = f_log("ws_ratio_enr", 0.0, 1e5, 5.0)
    sh_v, sh_m = f_log("shore_dev_enr", 0.0, 50.0, 2.0)
    rt_v, rt_m = f_log("res_time_enr_days", 0.0, 5e4, 5.0)
    kd_v, kd_m = f_log("kd_enr_m1", 0.0, 30.0, 2.0)

    elev_raw = bench["elev_enr_m"].values.astype(np.float64)
    has_elev = np.isfinite(elev_raw).astype(np.float32)
    elev_comb = np.where(np.isfinite(elev_raw), elev_raw, bench["elev_baro"].values)
    el_v = (np.log1p(np.clip(elev_comb + 200.0, 0.0, 7000.0)) / 5.0).astype(np.float32)

    rsvr_raw = bench["is_reservoir_enr"].values.astype(np.float64)
    has_rsvr = np.isfinite(rsvr_raw).astype(np.float32)
    rsvr_v = np.where(np.isfinite(rsvr_raw), rsvr_raw, 0.0).astype(np.float32)

    ice_raw = bench["ice_dur_days"].values.astype(np.float64)
    has_ice = np.isfinite(ice_raw).astype(np.float32)
    ice_v = np.where(np.isfinite(ice_raw), np.clip(ice_raw / 200.0, 0.0, 2.0), 0.0).astype(np.float32)

    # 24-dim strictly group-invariant static vector (ZERO sin/cos(lat, lon), ZERO hem!)
    st_inv_enr = np.column_stack([
        abs_lat_norm, coriolis_norm,
        md_v, md_m,
        ar_v, ar_m,
        mx_v, mx_m,
        cd_v, cd_m,
        el_v, has_elev,
        ws_v, ws_m,
        sh_v, sh_m,
        rt_v, rt_m,
        rsvr_v, has_rsvr,
        kd_v, kd_m,
        ice_v, has_ice,
    ]).astype(np.float32)
    assert np.isfinite(st_inv_enr).all()

    # Legacy 10-dim strictly group-invariant vector (for w/o EnrichedData ablation)
    omd_ok = np.isfinite(h_old_mean) & (h_old_mean > 0)
    oar_ok = np.isfinite(bench["area"].values) & (bench["area"].values > 0)
    omx_ok = np.isfinite(h_old_max) & (h_old_max > 0)
    ocd_ok = np.isfinite(bench["cond"].values) & (bench["cond"].values >= 0)
    st_inv_old = np.column_stack([
        abs_lat_norm, coriolis_norm,
        np.where(omd_ok, np.log1p(np.clip(h_old_mean, 0, 500)) / 3.0, 0.0), omd_ok.astype(np.float32),
        np.where(oar_ok, np.log1p(np.clip(bench["area"].fillna(0).values, 0, 1e6)) / 5.0, 0.0), oar_ok.astype(np.float32),
        np.where(omx_ok, np.log1p(np.clip(h_old_max, 0, 2000)) / 4.0, 0.0), omx_ok.astype(np.float32),
        np.where(ocd_ok, np.log1p(np.clip(bench["cond"].fillna(0).values, 0, 2e5)) / 6.0, 0.0), ocd_ok.astype(np.float32),
    ]).astype(np.float32)

    g_to_idx = {int(g): idx for idx, g in enumerate(bench["group"].values)}
    return st_inv_enr, st_inv_old, g_to_idx


def depth_mean_weights(z, bottom):
    """Analytic integrals of the log-linear hat basis against dz/H, truncated at the bed."""
    origin = z.double()[:-1]
    width = z.double().diff()
    length = torch.minimum((bottom.double().reshape(-1,1)-origin).clamp_min(0),width)
    base = Z_SCALE_LOG + origin
    t = length/base
    # Integral of log(1+t), stable even when the bed almost coincides with a node.
    primitive = torch.where(t < 1e-4, t.square()*(.5+t*(-1/6+t*(1/12-t/20))),
                            (1+t)*torch.log1p(t)-t)
    right = base*primitive/torch.log1p(width/base)
    weights = torch.nn.functional.pad(length-right,(0,1)) + torch.nn.functional.pad(right,(1,0))
    weights[:, -1] += (bottom.double().reshape(-1) - z[-1].double()).clamp_min(0)
    total = bottom.double().reshape(-1,1).clamp_min(0)
    normalized = weights/total.clamp_min(torch.finfo(torch.float64).tiny)
    normalized[:,0] += (total[:,0]==0)
    return normalized.to(z.dtype)



class LakeV2GPUBundle:
    """Fast GPU Data Bundle for GlobalLakeBench-13K v2 (100% Symmetry-Invariant, Zero Coordinate Leakage).

    Remaps Cross-Fitted PDE grid onto universal log-depth u-grid (0..500m) with raw deg-C in ch0
    so CoRe-NO's exact 0-th moment conservation & far-OOD physics fallback apply verbatim!
    """

    def __init__(self, pde_grid_path: Path, pde_hyst_path: Path, use_old_features: bool = False, device=None):
        import pandas as pd
        sys.path.insert(0, str(UNI_DIR / "scripts"))
        from common_data_eval import build_daily_forcing_14ch, build_or_load_profile_labels

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        met_daily = build_daily_forcing_14ch()
        met_raw = np.load(UNI_DIR / "weather_ncep" / "meteorology_full10_13k.npz", allow_pickle=False)
        bench = pd.read_csv(UNI_DIR / "benchmark_manifests" / "benchmark_v1_groups.csv")
        sites = pd.read_csv(BIG_DIR / "sites.csv", low_memory=False)
        st_enr, st_old, g_to_idx = build_symmetry_invariant_static_tables(bench, sites, met_raw)
        packed = torch.load(UNI_DIR / "cache" / "all13k_profiles_packed.pt", weights_only=True)
        labels = build_or_load_profile_labels(packed, bench, g_to_idx)

        self.bench = bench
        self.packed = packed
        self.g_to_idx = g_to_idx
        self.labels = labels
        self.use_old_features = use_old_features

        g14 = met_daily["grid14"][:, :, :8] if use_old_features else met_daily["grid14"]
        self.grid_gpu = torch.tensor(g14, device=self.device, dtype=torch.float16)
        self.lags_gpu = torch.tensor(LAGS_64, device=self.device, dtype=torch.long)

        st_base = st_old if use_old_features else st_enr
        self.st_group_gpu = torch.tensor(st_base, device=self.device, dtype=torch.float32)
        self.cell_group_gpu = torch.tensor(bench["cell_idx"].values, device=self.device, dtype=torch.long)
        self.H_group_gpu = torch.tensor(bench["h_eff_ext"].values, device=self.device, dtype=torch.float32).unsqueeze(1)
        self.lat_group_gpu = torch.tensor(bench["lat"].fillna(0.0).values, device=self.device, dtype=torch.float32)

        p_grp = packed["prof_group"].numpy()
        p_gidx = np.array([g_to_idx[int(g)] for g in p_grp], dtype=np.int32)
        self.prof_gidx_gpu = torch.tensor(p_gidx, device=self.device, dtype=torch.long)
        self.prof_day_gpu = packed["prof_day"].to(device=self.device, dtype=torch.long)
        self.prof_gidx_np = p_gidx

        pz = np.load(UNI_DIR / "cache" / "all13k_prof_pad16.npz", allow_pickle=False)
        self.z_pad_gpu = torch.tensor(pz["z_pad"], device=self.device, dtype=torch.float16)
        self.t_pad_gpu = torch.tensor(pz["t_pad"], device=self.device, dtype=torch.float16)
        self.m_pad_gpu = torch.tensor(pz["m_pad"], device=self.device, dtype=torch.float16)

        self.lbl_valid_gpu = torch.tensor(labels["valid_shape"], device=self.device, dtype=torch.float32)
        self.lbl_strat_gpu = torch.tensor(labels["is_strat"], device=self.device, dtype=torch.float32)
        self.lbl_iso_gpu = torch.tensor(labels["is_iso"], device=self.device, dtype=torch.float32)
        self.lbl_inv_gpu = torch.tensor(labels["is_inv"], device=self.device, dtype=torch.float32)
        self.lbl_turn_gpu = torch.tensor(labels["turn_win"], device=self.device, dtype=torch.float32)
        zth_clean = np.where(np.isfinite(labels["z_th"]), labels["z_th"], 0.0).astype(np.float32)
        self.lbl_zth_u_gpu = depth_to_u(torch.tensor(zth_clean, device=self.device, dtype=torch.float32))

        self.pde_grid_gpu = torch.tensor(np.load(pde_grid_path), device=self.device, dtype=torch.float16)
        self.pde_hyst_gpu = torch.tensor(np.load(pde_hyst_path), device=self.device, dtype=torch.float16)
        self.z_grid_m = u_to_depth(torch.linspace(0.0, 1.0, 32, device=self.device))

        n_days_g = np.maximum(bench["n_days"].values.astype(np.float64), 1.0)
        w_grp = np.clip(n_days_g ** 0.35, 1.0, 8.0) / n_days_g
        self.prof_sample_w = w_grp[p_gidx]
        self.forcing_ch = int(self.grid_gpu.shape[-1])
        self.static_dim = int(self.st_group_gpu.shape[-1]) + 2  # + sin_hem, cos_hem (ZERO hem sign!)
        self.support_dim = int(self.st_group_gpu.shape[-1]) + 6  # static + 6 forcing summary stats
        print(f"LakeV2GPUBundle ready in {time.time()-t0:.1f}s | forcing_ch={self.forcing_ch} static_dim={self.static_dim} support_dim={self.support_dim}", flush=True)

    def quadrature(self, prof_idx):
        return depth_mean_weights(self.z_grid_m, self.H_group_gpu[self.prof_gidx_gpu[prof_idx]])

    def _remap_pde_to_ugrid(self, pde_grid_h: torch.Tensor, H_eff: torch.Tensor) -> torch.Tensor:
        """Remap PDE 32-layer grid (z/H_eff in [0,1]) to universal u-grid (0..500m) with raw deg-C in ch0."""
        z_rel = torch.clamp(self.z_grid_m.view(1, -1) / (H_eff + 1e-4), 0.0, 1.0)
        pos = z_rel * (pde_grid_h.shape[1] - 1)
        lo = torch.floor(pos).long().clamp(0, pde_grid_h.shape[1] - 2)
        hi = lo + 1
        w = (pos - lo.float()).unsqueeze(-1)
        idx_lo = lo.unsqueeze(-1).expand(-1, -1, 4)
        idx_hi = hi.unsqueeze(-1).expand(-1, -1, 4)
        out = torch.gather(pde_grid_h, 1, idx_lo) * (1.0 - w) + torch.gather(pde_grid_h, 1, idx_hi) * w
        # Convert channel 0 back to raw deg-C (Stage 1 stored T/20.0) so CoReNO operates in exact physical units!
        out = out.clone()
        out[:, :, 0] = out[:, :, 0] * 20.0
        return out

    def fetch_batch(self, prof_idx: torch.Tensor, st_dropout: float = 0.0) -> Tuple[torch.Tensor, ...]:
        gidx = self.prof_gidx_gpu[prof_idx]
        days = self.prof_day_gpu[prof_idx]
        cells = self.cell_group_gpu[gidx]
        H_eff = self.H_group_gpu[gidx]
        lats = self.lat_group_gpu[gidx]

        ti = days - START_DAY
        lag_t = ti.unsqueeze(1) - self.lags_gpu.unsqueeze(0)
        outside = (lag_t < 0) | (lag_t >= N_DAYS_GRID)
        lag_clip = lag_t.clamp(0, N_DAYS_GRID - 1)
        met_seq = self.grid_gpu[lag_clip, cells.unsqueeze(1)].float()
        # Exogenous records outside the available weather calendar are missing.
        met_seq = met_seq.masked_fill(outside.unsqueeze(-1),0.)

        # STRICTLY HEMISPHERE-INVARIANT SEASONAL PHASE (NO `hem` sign feature!)
        phase = 2.0 * math.pi * (days.float() - 10957.0) / 365.2425 + torch.where(lats < 0.0, math.pi, 0.0)
        st_base = self.st_group_gpu[gidx]
        if st_dropout > 0.0 and not self.use_old_features:
            st_base = st_base.clone()
            # Randomly mask optional external features (mean_depth, res_time, kd) with EQUAL rate across ALL models!
            for v_col, m_col in ((2, 3), (16, 17), (20, 21)):
                dm = torch.rand(len(prof_idx), device=self.device) < st_dropout
                st_base[dm, v_col] = 0.0
                st_base[dm, m_col] = 0.0
        st_inv = torch.cat([st_base, torch.sin(phase).unsqueeze(1), torch.cos(phase).unsqueeze(1)], dim=1)

        # Symmetry-invariant Support Gate vector = [unmasked static_base, 6 forcing climate/energy stats]
        st_clean = self.st_group_gpu[gidx]
        f_stat = torch.cat([
            met_seq[:, :, :4].mean(dim=1),   # mean air/ema temps
            met_seq[:, :, :2].std(dim=1),    # seasonal variability
        ], dim=1)
        sup_vec = torch.cat([st_clean, f_stat], dim=1)

        pde_g = self._remap_pde_to_ugrid(self.pde_grid_gpu[prof_idx].float(), H_eff)
        pde_h = self.pde_hyst_gpu[prof_idx].float()
        return met_seq, st_inv, sup_vec, pde_g, pde_h
