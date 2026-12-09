"""ECCO v4r4 Forced North Atlantic Heat-Budget Closure & Dataset Preparation.

Zero-Login Public Reproducible Source (Path 2-NAS, Default) + Optional PO.DAAC Path 2A:
  - Native LLC90 Geometry (Harvard Dataverse, Forget et al. 2015, doi:10.7910/DVN/H8W5VW):
      Tile 10 (GRID.0011.nc, Western North Atlantic, rotated 90 deg CCW -> row=89-i, col=j)
      Tile 2  (GRID.0003.nc, Eastern North Atlantic, native row=j, col=i)
    Stitched seamlessly along -38 deg W (max |YC[:,89] - YC[:,90]| == 0.0, seam closure ~1.4e-4).
  - Official NASA/JPL ECCO v4r4 Daily Snapshots & Daily Fluxes (https://data.nas.nasa.gov/ecco/ECCOv4/Release4/):
      THETA, ETAN (00:00 UTC daily snapshots)
      ADVx_TH, ADVy_TH, DFxE_TH, DFyE_TH, TFLUX (exact daily mean fluxes over [d 00:00, d+1 00:00], dt=86400s)

Preregistered Benchmark Protocol (frozen BEFORE seeing held-out 2017 test results):
  - Domain: Stitched Tile 10 + Tile 2 cropped to rows [1:89], cols [12:140] (88 x 128 grid,
    lat [11.44N, 71.41N], lon [-119.35W, +12.54E], wet lon [-116.59W, +12.54E]), covering the
    coast-to-coast North Atlantic (Florida to Morocco at 26.5N RAPID-MOCHA, Gulf Stream, Labrador Sea,
    Subpolar Gyre) PLUS land-separated ocean basins (263-cell Eastern Pacific across Central America
    and 3 small Canadian Arctic channels totaling 61 cells) for a real-Earth multi-basin test.
  - Exact Closed Daily Finite-Volume Heat Budget on EVERY wet cell i:
      (H_i(t_{d+1}) - H_i(t_d)) / dt
        == -(1 / rA_i) * div_int(F_true(t_d)) + TFLUX_i(t_d) + F_open_bdry_i(t_d)   [W / m^2]
    where F_open_bdry_i is non-zero ONLY on the outer box rim (rows 0, 87 or cols 0, 127) and
    verified to close to ~0.024-0.027% median relative RMS (unmodeled residual e.g. geothermal/truncation).
  - Strict Temporal Splits (zero window leakage across year boundaries, full 4-season coverage):
      Train: 2014-2015 | Val: 2016 | Held-Out Test: 2017.
  - Preregistered Interior Cross-Section:
      Coast-to-coast North Atlantic 26.5N RAPID-MOCHA section inside the Atlantic connected
      component (15 deg away from all open boundaries; NEVER given as future input).

Usage:
  1. Quick 1-day closure verification (zero login):
       python -m earth_bench.prepare_ecco_v4r4 --mode nas-verify --out-dir data/ecco_natl
  2. Build resumable per-year shards & merge:
       python -m earth_bench.prepare_ecco_v4r4 --mode nas-build --out-dir data/ecco_natl --years 2014,2015 --workers 6
       python -m earth_bench.prepare_ecco_v4r4 --mode nas-merge --out-dir data/ecco_natl --years 2014,2015,2016,2017
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

RHO0 = 1029.0  # kg / m^3 (exact ECCO v4r4 rhoConst)
CP = 3994.0    # J / (kg * K) (exact ECCO v4r4 specific heat capacity)
DT_DAY = 86400.0

NAS_BASE = "https://data.nas.nasa.gov/ecco/ECCOv4/Release4"
DATAVERSE_GRID_URLS = {
    "GRID.0011.nc": "https://dataverse.harvard.edu/api/access/datafile/2845375",  # Tile 10 (West N. Atlantic)
    "GRID.0003.nc": "https://dataverse.harvard.edu/api/access/datafile/2845383",  # Tile 2  (East N. Atlantic)
}

# Stitched (90 x 180) crop covering full coast-to-coast N. Atlantic + E. Pacific + W. Mediterranean
CROP_R0, CROP_R1 = 1, 89     # 88 rows (11.4N .. 71.4N, strictly away from N/S tile seams)
CROP_C0, CROP_C1 = 12, 140   # 128 cols (-119.5W .. +11.5E, includes -38W Tile10/Tile2 seam at local col 78!)

PREREGISTERED_CONFIG = {
    "version": "ecco_v4r4_natl_stitched_v2_preregistered",
    "source": "NASA NAS ECCO v4r4 daily (public) + Harvard Dataverse doi:10.7910/DVN/H8W5VW LLC90 grid",
    "rho0": RHO0,
    "cp": CP,
    "dt_seconds": DT_DAY,
    "tiles": [10, 2],
    "crop_rows": [CROP_R0, CROP_R1],
    "crop_cols": [CROP_C0, CROP_C1],
    "grid_shape": [CROP_R1 - CROP_R0, CROP_C1 - CROP_C0],
    "train_years": [2014, 2015],
    "val_years": [2016],
    "test_years": [2017],
    "forecast_leads_days": [1, 5, 15, 30],
    "interior_section_target_lat_deg": 26.5,  # RAPID-MOCHA coast-to-coast Atlantic section
    "closure_gate_max_rel_rms": 1e-2,         # Abort exact-closure claim if unexplained residual >= 1%
}


def _rot10(a: np.ndarray) -> np.ndarray:
    """Rotate native LLC90 Tile 10 90 deg CCW so row=89-i (South->North) and col=j (West->East)."""
    return np.flip(np.swapaxes(a, -2, -1), axis=-2).copy()


def _download_with_retry(url: str, dst: Path, min_bytes: int = 50_000, max_retries: int = 5) -> bool:
    """Robust HTTPS download with retries and atomic rename; returns False on permanent 404."""
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return True
    tmp_dst = dst.with_suffix(dst.suffix + f".part.{os.getpid()}")
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ECCO-v4r4-research)"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                raise IOError(f"Short download ({len(data)} bytes) for {url}")
            tmp_dst.write_bytes(data)
            tmp_dst.replace(dst)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            wait = min(30.0, 2.0 * (1.8 ** attempt))
            time.sleep(wait)
        except Exception:
            wait = min(30.0, 2.0 * (1.8 ** attempt))
            time.sleep(wait)
        finally:
            if tmp_dst.exists():
                try:
                    tmp_dst.unlink()
                except OSError:
                    pass
    return False


def ensure_stitched_grid(grid_dir: Path) -> Dict[str, np.ndarray]:
    """Download/load Harvard Dataverse GRID.0011.nc (Tile 10) & GRID.0003.nc (Tile 2) and stitch."""
    import xarray as xr
    from scipy.ndimage import label

    grid_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in DATAVERSE_GRID_URLS.items():
        dst = grid_dir / fname
        if not dst.exists() or dst.stat().st_size < 10_000_000:
            print(f"[GRID] Downloading {fname} from Harvard Dataverse...", flush=True)
            ok = _download_with_retry(url, dst, min_bytes=10_000_000, max_retries=6)
            if not ok:
                # Fallback to curl -L if urllib fails
                subprocess.run(["curl", "-s", "-L", "--retry", "4", "-o", str(dst), url], check=True)

    g10 = xr.open_dataset(str(grid_dir / "GRID.0011.nc"))
    g2 = xr.open_dataset(str(grid_dir / "GRID.0003.nc"))

    def stitch(var: str) -> np.ndarray:
        return np.concatenate([_rot10(g10[var].values), g2[var].values], axis=-1).astype(np.float64)

    rA_full = stitch("RAC")
    drF = g10["DRF"].values.astype(np.float64)  # [50]
    rc = g10["RC"].values.astype(np.float64)    # [50] negative depth centers (m)
    hFacC_full = stitch("hFacC")                # [50, 90, 180]
    Depth_full = stitch("Depth")                # [90, 180]
    YC_full = stitch("YC")
    XC_full = stitch("XC")
    # Metric edge lengths/spacings for exact discrete Hodge star c_e = L_face / d_center!
    # On Tile 2: western face length = DYG, center spacing = DXC; southern face length = DXG, spacing = DYC.
    # On Tile 10 (rotated 90 CCW: row=89-i, col=j):
    #   western face of (r,c) is native southern face (j-1->j): face length = DXG10, spacing = DYC10!
    #   southern face of (r,c) (for r>=1) is the northern face of (r-1,c) == native western face of (j=c, i=90-r):
    #   face length = _rot10(DYG10)[r-1, c], center spacing = _rot10(DXC10)[r-1, c] (matches Fy_10 shift)!
    dyG_w_full = np.concatenate([_rot10(g10["DXG"].values), g2["DYG"].values], axis=-1).astype(np.float64)
    dxC_w_full = np.concatenate([_rot10(g10["DYC"].values), g2["DXC"].values], axis=-1).astype(np.float64)
    dxG_s_10_n = _rot10(g10["DYG"].values)
    dyC_s_10_n = _rot10(g10["DXC"].values)
    dxG_s_10 = np.empty_like(dxG_s_10_n)
    dyC_s_10 = np.empty_like(dyC_s_10_n)
    dxG_s_10[1:, :] = dxG_s_10_n[:-1, :]
    dxG_s_10[0, :] = dxG_s_10_n[0, :]
    dyC_s_10[1:, :] = dyC_s_10_n[:-1, :]
    dyC_s_10[0, :] = dyC_s_10_n[0, :]
    dxG_s_full = np.concatenate([dxG_s_10, g2["DXG"].values], axis=-1).astype(np.float64)
    dyC_s_full = np.concatenate([dyC_s_10, g2["DYC"].values], axis=-1).astype(np.float64)
    g10.close()
    g2.close()

    assert np.max(np.abs(YC_full[:, 89] - YC_full[:, 90])) < 1e-6, "Tile 10/Tile 2 seam latitude mismatch!"

    rs = slice(CROP_R0, CROP_R1)
    cs = slice(CROP_C0, CROP_C1)
    rA = rA_full[rs, cs]
    hFacC = hFacC_full[:, rs, cs]
    Depth = Depth_full[rs, cs]
    YC = YC_full[rs, cs]
    XC = XC_full[rs, cs]
    wet = (hFacC[0] > 0.0) & (Depth > 0.0)

    # Connected wet components inside cropped (88 x 128) box:
    # Largest component == North Atlantic; secondary components == Eastern Pacific & Mediterranean!
    lbl, ncc = label(wet)
    sizes = sorted([(int((lbl == k).sum()), k) for k in range(1, ncc + 1)], reverse=True)
    atl_mask = (lbl == sizes[0][1])

    return {
        "rA_full": rA_full,
        "hFacC_full": hFacC_full,
        "Depth_full": Depth_full,
        "drF": drF,
        "RC": rc,
        "rA": rA,
        "hFacC": hFacC,
        "Depth": Depth,
        "YC": YC,
        "XC": XC,
        "wet": wet,
        "comp_label": lbl.astype(np.int32),
        "atl_mask": atl_mask,
        "dyG_w": dyG_w_full[rs, cs],
        "dxC_w": dxC_w_full[rs, cs],
        "dxG_s": dxG_s_full[rs, cs],
        "dyC_s": dyC_s_full[rs, cs],
    }


def _list_available_doys(subpath: str, year: int) -> set:
    """Query NASA NAS HTML directory listing once per year to find exact available day-of-year folders."""
    url = f"{NAS_BASE}/{subpath}/{year}/"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                txt = r.read().decode(errors="replace")
            m = re.search(r"<tbody>(.*?)</tbody>", txt, re.S)
            if not m:
                return set()
            return set(int(n.rstrip("/")) for _, n in re.findall(r'<a href="([^"]+)"[^>]*>(?:<strong>)?(\d{3}/)(?:</strong>)?</a>', m.group(1)))
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return set()


def _day_url(kind: str, var: str, dt_obj: datetime.date) -> str:
    yr = dt_obj.year
    doy = dt_obj.timetuple().tm_yday
    ds = f"{yr:04d}_{dt_obj.month:02d}_{dt_obj.day:02d}"
    return f"{NAS_BASE}/{kind}/{var}/{yr:04d}/{doy:03d}/{var}_{ds}.nc"


def extract_snapshot_fields(
    th_path: Path,
    et_path: Path,
    grid: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Extract cropped (88 x 128) H [J/m^2], H_upper300 [J/m^2], SST [degC], ETAN [m]."""
    import xarray as xr

    dt_th = xr.open_dataset(str(th_path))
    dt_et = xr.open_dataset(str(et_path))
    th10 = _rot10(np.nan_to_num(dt_th["THETA"].isel(time=0, tile=10).values, nan=0.0))
    th2 = np.nan_to_num(dt_th["THETA"].isel(time=0, tile=2).values, nan=0.0)
    et10 = _rot10(np.nan_to_num(dt_et["ETAN"].isel(time=0, tile=10).values, nan=0.0))
    et2 = np.nan_to_num(dt_et["ETAN"].isel(time=0, tile=2).values, nan=0.0)
    dt_th.close()
    dt_et.close()

    rs, cs = slice(CROP_R0, CROP_R1), slice(CROP_C0, CROP_C1)
    th = np.concatenate([th10, th2], axis=-1)[:, rs, cs].astype(np.float64)
    et = np.concatenate([et10, et2], axis=-1)[rs, cs].astype(np.float64)

    wet = grid["wet"]
    Depth = grid["Depth"]
    drF = grid["drF"]
    hFacC = grid["hFacC"]
    rc = grid["RC"]

    s_star = np.where(wet, 1.0 + et / np.where(wet, Depth, 1.0), 0.0)
    dz = drF[:, None, None] * hFacC * s_star[None, :, :]
    H_full = RHO0 * CP * np.sum(dz * th, axis=0)
    upper_mask = (rc >= -300.0)[:, None, None]
    H_u300 = RHO0 * CP * np.sum(dz * th * upper_mask, axis=0)
    sst = np.where(wet, th[0], 0.0)
    et_w = np.where(wet, et, 0.0)
    return {
        "H": H_full,
        "H_upper300": H_u300,
        "SST": sst,
        "ETAN": et_w,
    }


def extract_daily_flux_fields(
    ax_path: Path,
    ay_path: Path,
    dx_path: Path,
    dy_path: Path,
    tf_path: Path,
    grid: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Extract exact stitched internal fluxes Fx_int, Fy_int [W], TFLUX [W/m^2], F_open_bdry [W/m^2]."""
    import xarray as xr

    def load_sum(p: Path, var: str, tile: int) -> np.ndarray:
        ds = xr.open_dataset(str(p))
        v = np.nan_to_num(ds[var].isel(time=0, tile=tile).values.astype(np.float64), nan=0.0)
        ds.close()
        return np.sum(v, axis=0)

    Fx2 = RHO0 * CP * (load_sum(ax_path, "ADVx_TH", 2) + load_sum(dx_path, "DFxE_TH", 2))
    Fy2 = RHO0 * CP * (load_sum(ay_path, "ADVy_TH", 2) + load_sum(dy_path, "DFyE_TH", 2))
    Fx10_nat = RHO0 * CP * (load_sum(ax_path, "ADVx_TH", 10) + load_sum(dx_path, "DFxE_TH", 10))
    Fy10_nat = RHO0 * CP * (load_sum(ay_path, "ADVy_TH", 10) + load_sum(dy_path, "DFyE_TH", 10))

    Fe_10 = _rot10(Fy10_nat)           # western face (+eastward)
    Fn_10_north = -_rot10(Fx10_nat)    # northern face (+northward)
    Fy_10 = np.zeros_like(Fe_10)
    Fy_10[1:, :] = Fn_10_north[:-1, :]  # southern face of r = northern face of r-1 (exact for r>=1!)

    Fx_all = np.concatenate([Fe_10, Fx2], axis=1)   # [90, 180], western face of (r, c), +eastward
    Fy_all = np.concatenate([Fy_10, Fy2], axis=1)   # [90, 180], southern face of (r, c), +northward

    ds_tf = xr.open_dataset(str(tf_path))
    tflux_full = np.concatenate([
        _rot10(np.nan_to_num(ds_tf["TFLUX"].isel(time=0, tile=10).values, nan=0.0)),
        np.nan_to_num(ds_tf["TFLUX"].isel(time=0, tile=2).values, nan=0.0),
    ], axis=1).astype(np.float64)
    ds_tf.close()

    # Exact total horizontal flux convergence inside crop [CROP_R0:CROP_R1, CROP_C0:CROP_C1]:
    # For cell (r, c) in full coords:
    #   conv_total = (Fx[r, c] - Fx[r, c+1]) + (Fy[r, c] - Fy[r+1, c])
    # Decompose into:
    #   1) Internal wet-wet edges strictly inside crop:
    #        Fx_int[lr, lc] = Fx_all[R0+lr, C0+lc] for lc in [1..W-1] (0 at lc=0)
    #        Fy_int[lr, lc] = Fy_all[R0+lr, C0+lc] for lr in [1..H-1] (0 at lr=0)
    #   2) Open-boundary rim inflow/outflow F_open_bdry [W/m^2] (ONLY non-zero at lr=0, H-1 or lc=0, W-1!):
    H_c = CROP_R1 - CROP_R0
    W_c = CROP_C1 - CROP_C0
    wet = grid["wet"]
    rA = grid["rA"]

    Fx_crop = Fx_all[CROP_R0:CROP_R1, CROP_C0:CROP_C1 + 1]  # [H, W+1]
    Fy_crop = Fy_all[CROP_R0:CROP_R1 + 1, CROP_C0:CROP_C1]  # [H+1, W]

    # Internal faces (between two cells inside crop):
    Fx_int = Fx_crop[:, 1:W_c].copy()  # [H, W-1], face between (r, c) and (r, c+1), +eastward
    Fy_int = Fy_crop[1:H_c, :].copy()  # [H-1, W], face between (r, c) and (r+1, c), +northward
    # Zero out any face touching dry land (MITgcm already zeros these, enforce cleanly)
    Fx_int *= (wet[:, :-1] & wet[:, 1:])
    Fy_int *= (wet[:-1, :] & wet[1:, :])

    # Open-boundary rim convergence [W] -> [W/m^2]
    bdry_W = np.zeros((H_c, W_c), dtype=np.float64)
    bdry_W[:, 0] += Fx_crop[:, 0]     # inflow across western rim
    bdry_W[:, -1] -= Fx_crop[:, -1]   # outflow across eastern rim
    bdry_W[0, :] += Fy_crop[0, :]     # inflow across southern rim
    bdry_W[-1, :] -= Fy_crop[-1, :]   # outflow across northern rim
    F_open_bdry = np.where(wet, bdry_W / np.where(wet, rA, 1.0), 0.0)

    tflux = np.where(wet, tflux_full[CROP_R0:CROP_R1, CROP_C0:CROP_C1], 0.0)

    # Compute exact coast-to-coast Atlantic 26.5N RAPID-MOCHA signed northward heat transport (PW)!
    atl_mask = grid["atl_mask"]
    north_atl = atl_mask & (grid["YC"] >= PREREGISTERED_CONFIG["interior_section_target_lat_deg"])
    q_265_W = 0.0
    # Internal x-faces: Fx_int[r, c] flows (r, c) -> (r, c+1)
    x_s2n = atl_mask[:, :-1] & atl_mask[:, 1:] & (~north_atl[:, :-1]) & north_atl[:, 1:]
    x_n2s = atl_mask[:, :-1] & atl_mask[:, 1:] & north_atl[:, :-1] & (~north_atl[:, 1:])
    q_265_W += float(Fx_int[x_s2n].sum() - Fx_int[x_n2s].sum())
    # Internal y-faces: Fy_int[r, c] flows (r, c) -> (r+1, c)
    y_s2n = atl_mask[:-1, :] & atl_mask[1:, :] & (~north_atl[:-1, :]) & north_atl[1:, :]
    y_n2s = atl_mask[:-1, :] & atl_mask[1:, :] & north_atl[:-1, :] & (~north_atl[1:, :])
    q_265_W += float(Fy_int[y_s2n].sum() - Fy_int[y_n2s].sum())

    return {
        "Fx_int": Fx_int,            # [88, 127] W
        "Fy_int": Fy_int,            # [87, 128] W
        "TFLUX": tflux,              # [88, 128] W/m^2
        "F_open_bdry": F_open_bdry,  # [88, 128] W/m^2 (strictly 0 on interior!)
        "Q_rapid_265_PW": q_265_W * 1e-15,
    }


def compute_day_closure_rel_rms(
    H0: np.ndarray,
    H1: np.ndarray,
    flux_dict: Dict[str, np.ndarray],
    grid: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Verify exact daily finite-volume heat-budget closure across ALL wet cells in crop."""
    wet = grid["wet"]
    rA = grid["rA"]
    Fx_int = flux_dict["Fx_int"]
    Fy_int = flux_dict["Fy_int"]

    conv_int = np.zeros_like(rA)
    conv_int[:, 1:] += Fx_int
    conv_int[:, :-1] -= Fx_int
    conv_int[1:, :] += Fy_int
    conv_int[:-1, :] -= Fy_int

    tend = np.where(wet, (H1 - H0) / DT_DAY, 0.0)
    rhs = np.where(wet, conv_int / np.where(wet, rA, 1.0) + flux_dict["TFLUX"] + flux_dict["F_open_bdry"], 0.0)
    res = (tend - rhs)[wet]
    sig = tend[wet]
    rms_res = float(np.sqrt(np.mean(res ** 2)))
    rms_sig = float(np.sqrt(np.mean(sig ** 2)))
    rel_rms = rms_res / max(rms_sig, 1e-30)
    basin_tend_pw = float(np.sum(tend[wet] * rA[wet])) * 1e-15
    basin_rhs_pw = float(np.sum(rhs[wet] * rA[wet])) * 1e-15
    return {
        "n_wet_cells": int(wet.sum()),
        "tendency_rms_W_m2": rms_sig,
        "closure_residual_rms_W_m2": rms_res,
        "closure_rel_rms": rel_rms,
        "basin_tendency_PW": basin_tend_pw,
        "basin_rhs_PW": basin_rhs_pw,
        "basin_diff_PW": abs(basin_tend_pw - basin_rhs_pw),
        "Q_rapid_265_PW": float(flux_dict["Q_rapid_265_PW"]),
        "gate_pass": bool(rel_rms < PREREGISTERED_CONFIG["closure_gate_max_rel_rms"]),
    }


def _fetch_and_extract_single_day(
    dt_obj: datetime.date,
    need_flux: bool,
    grid: Dict[str, np.ndarray],
    scratch_dir: Path,
) -> Optional[Dict[str, object]]:
    """Download one day's NAS files into scratch, extract compact Tile10+Tile2 arrays, delete raw .nc."""
    tag = dt_obj.strftime("%Y%m%d")
    day_tmp = scratch_dir / f"day_{tag}"
    day_tmp.mkdir(parents=True, exist_ok=True)
    try:
        files_needed = [
            ("THETA", "nctiles_daily_snapshots", 15_000_000),
            ("ETAN", "nctiles_daily_snapshots", 500_000),
        ]
        if need_flux:
            files_needed += [
                ("ADVx_TH", "nctiles_daily", 15_000_000),
                ("ADVy_TH", "nctiles_daily", 15_000_000),
                ("DFxE_TH", "nctiles_daily", 15_000_000),
                ("DFyE_TH", "nctiles_daily", 15_000_000),
                ("TFLUX", "nctiles_daily", 500_000),
            ]
        paths: Dict[str, Path] = {}
        for var, kind, min_b in files_needed:
            dst = day_tmp / f"{var}.nc"
            ok = _download_with_retry(_day_url(kind, var, dt_obj), dst, min_bytes=min_b, max_retries=5)
            if not ok:
                return None
            paths[var] = dst

        snap = extract_snapshot_fields(paths["THETA"], paths["ETAN"], grid)
        out: Dict[str, object] = {
            "date": dt_obj.isoformat(),
            "doy": int(dt_obj.timetuple().tm_yday),
            "H": snap["H"].astype(np.float32),
            "H_upper300": snap["H_upper300"].astype(np.float32),
            "SST": snap["SST"].astype(np.float32),
            "ETAN": snap["ETAN"].astype(np.float32),
            "has_flux": False,
        }
        if need_flux:
            flx = extract_daily_flux_fields(
                paths["ADVx_TH"], paths["ADVy_TH"], paths["DFxE_TH"], paths["DFyE_TH"], paths["TFLUX"], grid
            )
            out.update({
                "has_flux": True,
                "Fx_int": flx["Fx_int"].astype(np.float32),
                "Fy_int": flx["Fy_int"].astype(np.float32),
                "TFLUX": flx["TFLUX"].astype(np.float32),
                "F_open_bdry": flx["F_open_bdry"].astype(np.float32),
                "Q_rapid_265_PW": float(flx["Q_rapid_265_PW"]),
            })
        return out
    finally:
        # Immediately clean up raw 100 MB NetCDF files so disk usage stays tiny!
        for p in day_tmp.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            day_tmp.rmdir()
        except OSError:
            pass


def build_year_shard(
    year: int,
    out_dir: Path,
    grid: Dict[str, np.ndarray],
    workers: int = 6,
) -> Path:
    """Build resumable exact-closure yearly shard `ecco_natl_{year}.pt` (includes Jan 1 of year+1 snap)."""
    import torch

    shard_path = out_dir / f"ecco_natl_{year}.pt"
    partial_dir = out_dir / f"days_{year}"
    partial_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = out_dir / f"tmp_dl_{year}"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Calendar days strictly within `year` (ZERO cross-year snapshots or targets!)
    d0 = datetime.date(year, 1, 1)
    d1 = datetime.date(year + 1, 1, 1)
    all_dates: List[Tuple[datetime.date, bool]] = []
    cur = d0
    while cur < d1:
        all_dates.append((cur, True))
        cur += datetime.timedelta(days=1)

    # Query available folders once so we never waste time on known missing days!
    avail_snap = _list_available_doys("nctiles_daily_snapshots/THETA", year)
    avail_flux = _list_available_doys("nctiles_daily/TFLUX", year)
    avail_snap_next: set = set()

    tasks: List[Tuple[datetime.date, bool]] = []
    for dt_obj, need_flx in all_dates:
        day_pt = partial_dir / f"{dt_obj.strftime('%Y%m%d')}.pt"
        if day_pt.exists():
            continue
        doy = dt_obj.timetuple().tm_yday
        if dt_obj.year == year:
            if avail_snap and (doy not in avail_snap):
                continue
            want_flx = need_flx and ((not avail_flux) or (doy in avail_flux))
        else:
            if avail_snap_next and (doy not in avail_snap_next):
                continue
            want_flx = False
        tasks.append((dt_obj, want_flx))

    print(f"[YEAR {year}] Pending days to stream: {len(tasks)} (already cached: {len(list(partial_dir.glob('*.pt')))})", flush=True)
    t0 = time.time()
    done = 0
    ok_cnt = 0

    def _worker(item: Tuple[datetime.date, bool]) -> Tuple[str, bool]:
        dt_obj, want_flx = item
        rec = _fetch_and_extract_single_day(dt_obj, want_flx, grid, scratch_dir)
        if rec is None:
            return dt_obj.isoformat(), False
        day_pt = partial_dir / f"{dt_obj.strftime('%Y%m%d')}.pt"
        tmp_pt = partial_dir / f"{dt_obj.strftime('%Y%m%d')}.pt.tmp"
        torch.save(rec, str(tmp_pt))
        tmp_pt.replace(day_pt)
        return dt_obj.isoformat(), True

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker, it) for it in tasks]
            for fut in concurrent.futures.as_completed(futs):
                d_str, is_ok = fut.result()
                done += 1
                if is_ok:
                    ok_cnt += 1
                if done % 20 == 0 or done == len(tasks):
                    rate = done / max(time.time() - t0, 1e-3)
                    eta_m = (len(tasks) - done) / max(rate, 1e-6) / 60.0
                    print(f"  [YEAR {year}] {done}/{len(tasks)} done (ok={ok_cnt}), {rate*60:.1f} days/min, ETA={eta_m:.1f}m", flush=True)

    # Assemble chronological shard and verify exact daily closure on EVERY valid consecutive pair!
    day_files = sorted(partial_dir.glob("*.pt"))
    records = [torch.load(str(p), map_location="cpu", weights_only=False) for p in day_files]
    dates_list = [r["date"] for r in records]
    H_arr = np.stack([r["H"] for r in records], axis=0)
    H300_arr = np.stack([r["H_upper300"] for r in records], axis=0)
    SST_arr = np.stack([r["SST"] for r in records], axis=0)
    ETAN_arr = np.stack([r["ETAN"] for r in records], axis=0)
    doy_arr = np.array([r["doy"] for r in records], dtype=np.int32)

    N = len(records)
    H_c, W_c = grid["wet"].shape
    Fx_arr = np.zeros((N, H_c, W_c - 1), dtype=np.float32)
    Fy_arr = np.zeros((N, H_c - 1, W_c), dtype=np.float32)
    TF_arr = np.zeros((N, H_c, W_c), dtype=np.float32)
    FB_arr = np.zeros((N, H_c, W_c), dtype=np.float32)
    Q265_arr = np.zeros((N,), dtype=np.float64)
    valid_step = np.zeros((N,), dtype=bool)
    closure_rel = np.full((N,), np.nan, dtype=np.float64)

    for idx in range(N - 1):
        r0 = records[idx]
        r1 = records[idx + 1]
        d_cur = datetime.date.fromisoformat(r0["date"])
        d_nxt = datetime.date.fromisoformat(r1["date"])
        if d_cur.year != year or d_nxt.year != year or (d_nxt - d_cur).days != 1 or not r0.get("has_flux", False):
            continue
        Fx_arr[idx] = r0["Fx_int"]
        Fy_arr[idx] = r0["Fy_int"]
        TF_arr[idx] = r0["TFLUX"]
        FB_arr[idx] = r0["F_open_bdry"]
        Q265_arr[idx] = r0["Q_rapid_265_PW"]
        rep = compute_day_closure_rel_rms(
            r0["H"].astype(np.float64),
            r1["H"].astype(np.float64),
            {
                "Fx_int": r0["Fx_int"].astype(np.float64),
                "Fy_int": r0["Fy_int"].astype(np.float64),
                "TFLUX": r0["TFLUX"].astype(np.float64),
                "F_open_bdry": r0["F_open_bdry"].astype(np.float64),
                "Q_rapid_265_PW": r0["Q_rapid_265_PW"],
            },
            grid,
        )
        closure_rel[idx] = rep["closure_rel_rms"]
        if rep["gate_pass"]:
            valid_step[idx] = True
        else:
            print(f"  [WARN {year}] Day {r0['date']} closure_rel_rms={rep['closure_rel_rms']:.4e} >= 1e-2 (excluded)", flush=True)

    fin_closures = closure_rel[np.isfinite(closure_rel)]
    valid_closures = closure_rel[valid_step]
    summary = {
        "year": year,
        "n_snapshots": N,
        "n_candidate_transitions": int(len(fin_closures)),
        "n_valid_transitions": int(valid_step.sum()),
        "n_excluded_by_closure_gate": int(len(fin_closures) - int(valid_step.sum())),
        "pre_gate_closure_rel_rms_median": float(np.median(fin_closures)) if len(fin_closures) else float("nan"),
        "pre_gate_closure_rel_rms_max": float(np.max(fin_closures)) if len(fin_closures) else float("nan"),
        "closure_rel_rms_median": float(np.median(valid_closures)) if len(valid_closures) else float("nan"),
        "closure_rel_rms_max": float(np.max(valid_closures)) if len(valid_closures) else float("nan"),
        "Q_rapid_265_mean_PW": float(Q265_arr[valid_step].mean()) if valid_step.any() else float("nan"),
        "Q_rapid_265_std_PW": float(Q265_arr[valid_step].std()) if valid_step.any() else float("nan"),
    }
    print(f"[YEAR {year} SUMMARY] {json.dumps(summary)}", flush=True)

    shard = {
        "year": year,
        "dates": dates_list,
        "doy": torch.from_numpy(doy_arr),
        "H": torch.from_numpy(H_arr),
        "H_upper300": torch.from_numpy(H300_arr),
        "SST": torch.from_numpy(SST_arr),
        "ETAN": torch.from_numpy(ETAN_arr),
        "Fx_int": torch.from_numpy(Fx_arr),
        "Fy_int": torch.from_numpy(Fy_arr),
        "TFLUX": torch.from_numpy(TF_arr),
        "F_open_bdry": torch.from_numpy(FB_arr),
        "Q_rapid_265_PW": torch.from_numpy(Q265_arr),
        "valid_step": torch.from_numpy(valid_step),
        "closure_rel_rms": torch.from_numpy(closure_rel),
        "summary": summary,
    }
    torch.save(shard, str(shard_path))
    return shard_path


def merge_year_shards(out_dir: Path, years: List[int], grid: Dict[str, np.ndarray]) -> Path:
    """Merge verified yearly shards into single self-contained `ecco_natl_merged.pt`."""
    import torch

    shards = {}
    for yr in years:
        p = out_dir / f"ecco_natl_{yr}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Missing yearly shard: {p}")
        shards[yr] = torch.load(str(p), map_location="cpu", weights_only=False)

    merged = {
        "config": PREREGISTERED_CONFIG,
        "grid": {
            k: torch.from_numpy(v.astype(np.float32 if v.dtype == np.float64 else v.dtype))
            for k, v in grid.items()
            if k in ("rA", "Depth", "YC", "XC", "wet", "comp_label", "atl_mask", "dyG_w", "dxC_w", "dxG_s", "dyC_s")
        },
        "years": shards,
    }
    dst = out_dir / f"ecco_natl_{years[0]}_{years[-1]}.pt"
    torch.save(merged, str(dst))
    print(f"[MERGED] Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["nas-verify", "nas-build", "nas-merge"], default="nas-verify")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--years", type=str, default="2014,2015,2016,2017")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preregistered_ecco_config.json").write_text(
        json.dumps(PREREGISTERED_CONFIG, indent=2), encoding="utf-8"
    )
    grid = ensure_stitched_grid(out_dir / "grid")

    if args.mode == "nas-verify":
        scratch = out_dir / "tmp_verify"
        scratch.mkdir(parents=True, exist_ok=True)
        d0 = datetime.date(2014, 1, 2)
        d1 = datetime.date(2014, 1, 3)
        r0 = _fetch_and_extract_single_day(d0, True, grid, scratch)
        r1 = _fetch_and_extract_single_day(d1, False, grid, scratch)
        assert r0 is not None and r1 is not None, "Failed to fetch verification day from NASA NAS"
        rep = compute_day_closure_rel_rms(
            r0["H"].astype(np.float64),
            r1["H"].astype(np.float64),
            {
                "Fx_int": r0["Fx_int"].astype(np.float64),
                "Fy_int": r0["Fy_int"].astype(np.float64),
                "TFLUX": r0["TFLUX"].astype(np.float64),
                "F_open_bdry": r0["F_open_bdry"].astype(np.float64),
                "Q_rapid_265_PW": r0["Q_rapid_265_PW"],
            },
            grid,
        )
        (out_dir / "ecco_closure_gate_verify.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("[ECCO STITCHED CLOSURE GATE]", json.dumps(rep, indent=2), flush=True)
        if not rep["gate_pass"]:
            raise RuntimeError(f"ECCO closure gate FAILED: {rep['closure_rel_rms']:.4e}")
        return

    years = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    if args.mode == "nas-build":
        for yr in years:
            build_year_shard(yr, out_dir, grid, workers=args.workers)
    elif args.mode == "nas-merge":
        merge_year_shards(out_dir, years, grid)


if __name__ == "__main__":
    main()
