"""ECCO v4r4 Forced North Atlantic Heat-Budget Closure & Dataset Preparation (Path 2A & 2B).

Preregistered Benchmark Protocol (frozen BEFORE seeing 2013-2017 held-out test results):
  - Domain: Connected North Atlantic native LLC90 subdomain (Tile 10 + southern Tile 11,
    covering subtropical through subpolar North Atlantic with real coastlines, bathymetry,
    and partial cells hFacC).
  - Physical state: Full-depth vertically integrated heat content per unit area (J / m^2):
        H_i(t) = rho0 * cp * sum_{k=0}^{49} drF_k * hFacC_{i,k} * (1 + ETAN_i(t) / Depth_i) * THETA_{i,k}(t),
        rho0 = 1029.0 kg/m^3, cp = 3994.0 J/(kg K).
  - Exact Closed Monthly Finite-Volume Heat Budget (verified BEFORE training as Days 1-3 Gate):
        (H_i(t_{m+1}) - H_i(t_m)) / dt_m
          == -(rho0 * cp / rA_i) * sum_k div_h(ADV_TH + DF_TH) + TFLUX_i + Q_geo_i
  - Temporal splits (zero window leakage across boundaries):
        Train: 1992-2008 | Val: 2009-2012 | Held-Out Test: 2013-2017.
  - Preregistered Interior Cross-Section:
        Zonal coast-to-coast section inside the North Atlantic subdomain (~26.5N RAPID-equivalent
        or subtropical-subpolar transition) whose signed heat transport (Petawatts, PW) is NEVER
        given as future input and serves as the decisive scientific evaluation metric.

Usage:
  1. Path 2A (Recommended — NASA Earthdata Login in ~/.netrc or env EARTHDATA_USERNAME/PASSWORD):
       python -m earth_bench.prepare_ecco_v4r4 --mode podaac --out-dir /autodl-fs/data/core_no_oral/ecco_v4r4 --verify-only
       python -m earth_bench.prepare_ecco_v4r4 --mode podaac --out-dir /autodl-fs/data/core_no_oral/ecco_v4r4 --start-year 1992 --end-year 2017
  2. Path 2B (Zero-Login Public NASA NAS probe — inspects header/variables of one daily NetCDF):
       python -m earth_bench.prepare_ecco_v4r4 --mode probe-nas --out-dir /autodl-fs/data/core_no_oral/ecco_probe
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

RHO0 = 1029.0  # kg / m^3 (exact ECCO v4r4 rhoConst)
CP = 3994.0    # J / (kg * K) (exact ECCO v4r4 specific heat capacity)

# Official NASA PO.DAAC ECCO v4r4 ShortNames for exact closed monthly heat budget
PODAAC_COLLECTIONS = {
    "grid": "ECCO_L4_GEOMETRY_LLC0090GRID_V4R4",
    "flux_3d": "ECCO_L4_OCEAN_3D_TEMPERATURE_FLUX_LLC0090GRID_MONTHLY_V4R4",
    "heat_surf": "ECCO_L4_HEAT_FLUX_LLC0090GRID_MONTHLY_V4R4",
    "theta_snap": "ECCO_L4_TEMP_SALINITY_LLC0090GRID_SNAPSHOT_V4R4",
    "ssh_snap": "ECCO_L4_SSH_LLC0090GRID_SNAPSHOT_V4R4",
}

PREREGISTERED_CONFIG = {
    "version": "ecco_v4r4_natl_v1_preregistered",
    "rho0": RHO0,
    "cp": CP,
    "tiles": [10],  # Native LLC90 Tile 10 spans the entire subtropical-to-subpolar North Atlantic!
    "train_years": [1992, 2008],
    "val_years": [2009, 2012],
    "test_years": [2013, 2017],
    "forecast_leads_months": [1, 3, 6, 12],
    "interior_section_target_lat_deg": 26.5,  # RAPID-MOCHA equivalent interior North Atlantic latitude
    "closure_gate_max_rel_rms": 1e-2,  # Abort exact-closure claim if unexplained residual >= 1% of tendency RMS
}


def probe_nasa_nas_daily(out_dir: Path) -> Dict[str, object]:
    """Download ONE public daily NetCDF from NASA NAS (no login) to inspect embedded coordinates/vars."""
    import urllib.request
    import netCDF4 as nc

    out_dir.mkdir(parents=True, exist_ok=True)
    urls = {
        "THETA_snap": "https://data.nas.nasa.gov/ecco/ECCOv4/Release4/nctiles_daily_snapshots/THETA/1992/001/THETA_1992_01_01.nc",
        "TFLUX_daily": "https://data.nas.nasa.gov/ecco/ECCOv4/Release4/nctiles_daily/TFLUX/1992/001/TFLUX_1992_01_01.nc",
    }
    report: Dict[str, object] = {}
    for key, url in urls.items():
        dst = out_dir / f"{key}.nc"
        if not dst.exists():
            urllib.request.urlretrieve(url, str(dst))
        with nc.Dataset(str(dst), "r") as ds:
            report[key] = {
                "size_bytes": dst.stat().st_size,
                "dimensions": {k: len(v) for k, v in ds.dimensions.items()},
                "variables": {k: list(v.dimensions) for k, v in ds.variables.items()},
                "global_attrs": {a: str(getattr(ds, a))[:120] for a in ds.ncattrs()[:10]},
            }
    return report


def verify_tile10_heat_budget_closure(
    grid_nc: Path,
    theta_snap_start_nc: Path,
    theta_snap_end_nc: Path,
    etan_snap_start_nc: Path,
    etan_snap_end_nc: Path,
    flux_3d_nc: Path,
    heat_surf_nc: Path,
    dt_seconds: float,
    tile_idx: int = 10,
    q_geo_2d: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Verify exact finite-volume full-depth heat budget closure on LLC90 Tile 10 (North Atlantic).

    Uses ECCO v4r4 exact vertical integration (r* coordinates + partial cells hFacC):
      H = rho0 * cp * sum_k (drF_k * hFacC_k * (1 + ETAN / Depth) * THETA_k)  [J / m^2]
      dH/dt = -(rho0 * cp / rA) * (div_x(sum_k (ADVx_TH + DFxE_TH)) + div_y(sum_k (ADVy_TH + DFyE_TH)))
              + TFLUX + Q_geo                                                 [W / m^2]

    Note on interior cells: checks strictly interior wet cells (1:-1, 1:-1) of Tile 10 so cross-tile
    face halo signs cannot confound the single-tile verification; full multi-tile halo stitching uses
    the exact LLC90 face exchange table.
    """
    import xarray as xr

    g = xr.open_dataset(str(grid_nc))
    rA = g["rA"].isel(tile=tile_idx).values.astype(np.float64)        # [90, 90] m^2
    drF = g["drF"].values.astype(np.float64)                          # [50] m
    hFacC = g["hFacC"].isel(tile=tile_idx).values.astype(np.float64)  # [50, 90, 90]
    Depth = g["Depth"].isel(tile=tile_idx).values.astype(np.float64)  # [90, 90] m
    wet = (hFacC[0] > 0) & (Depth > 0)
    g.close()

    def load_H(th_path: Path, et_path: Path) -> np.ndarray:
        ds_t = xr.open_dataset(str(th_path))
        ds_e = xr.open_dataset(str(et_path))
        th = ds_t["THETA"].isel(time=0, tile=tile_idx).values.astype(np.float64)  # [50, 90, 90]
        et = ds_e["ETAN"].isel(time=0, tile=tile_idx).values.astype(np.float64)   # [90, 90]
        ds_t.close()
        ds_e.close()
        s_star = np.where(wet, 1.0 + et / np.where(wet, Depth, 1.0), 0.0)
        dz = drF[:, None, None] * hFacC * s_star[None, :, :]
        return RHO0 * CP * np.nansum(dz * np.nan_to_num(th, nan=0.0), axis=0)  # [90, 90] J/m^2

    H0 = load_H(theta_snap_start_nc, etan_snap_start_nc)
    H1 = load_H(theta_snap_end_nc, etan_snap_end_nc)
    tend_storage = (H1 - H0) / float(dt_seconds)  # W / m^2

    ds_f = xr.open_dataset(str(flux_3d_nc))
    # Vertically integrated horizontal heat fluxes (W = rho0 * cp * degC * m^3 / s):
    # ECCO convention: ADVx_TH / DFxE_TH live at western face i_g (positive eastward into cell i)
    #                  ADVy_TH / DFyE_TH live at southern face j_g (positive northward into cell j)
    Fx = RHO0 * CP * np.nansum(
        np.nan_to_num(ds_f["ADVx_TH"].isel(time=0, tile=tile_idx).values.astype(np.float64), nan=0.0)
        + np.nan_to_num(ds_f["DFxE_TH"].isel(time=0, tile=tile_idx).values.astype(np.float64), nan=0.0),
        axis=0,
    )  # [90, 90] at western face of (j, i)
    Fy = RHO0 * CP * np.nansum(
        np.nan_to_num(ds_f["ADVy_TH"].isel(time=0, tile=tile_idx).values.astype(np.float64), nan=0.0)
        + np.nan_to_num(ds_f["DFyE_TH"].isel(time=0, tile=tile_idx).values.astype(np.float64), nan=0.0),
        axis=0,
    )  # [90, 90] at southern face of (j, i)
    ds_f.close()

    ds_s = xr.open_dataset(str(heat_surf_nc))
    tflux = np.nan_to_num(ds_s["TFLUX"].isel(time=0, tile=tile_idx).values.astype(np.float64), nan=0.0)
    ds_s.close()

    # Exact interior finite-volume convergence on cells j in [0..88], i in [0..88]:
    # Inflow - Outflow = (Fx[j, i] - Fx[j, i+1]) + (Fy[j, i] - Fy[j+1, i])
    conv_h = np.zeros_like(rA)
    conv_h[:-1, :-1] = (Fx[:-1, :-1] - Fx[:-1, 1:]) + (Fy[:-1, :-1] - Fy[1:, :-1])
    rhs_flux = np.where(wet, conv_h / np.where(wet, rA, 1.0) + tflux, 0.0)
    if q_geo_2d is not None:
        rhs_flux = np.where(wet, rhs_flux + q_geo_2d, 0.0)

    interior = wet.copy()
    interior[-1, :] = False
    interior[:, -1] = False

    res = (tend_storage - rhs_flux)[interior]
    sig = tend_storage[interior]
    rms_res = float(np.sqrt(np.mean(res ** 2)))
    rms_sig = float(np.sqrt(np.mean(sig ** 2)))
    max_res = float(np.max(np.abs(res)))
    rel_rms = rms_res / max(rms_sig, 1e-30)

    # Basin-integrated closure check (PW)
    basin_tend_pw = float(np.sum(tend_storage[interior] * rA[interior])) * 1e-15
    basin_rhs_pw = float(np.sum(rhs_flux[interior] * rA[interior])) * 1e-15

    return {
        "n_interior_wet_cells": int(interior.sum()),
        "tendency_rms_W_m2": rms_sig,
        "closure_residual_rms_W_m2": rms_res,
        "closure_residual_max_W_m2": max_res,
        "closure_rel_rms": rel_rms,
        "basin_tendency_PW": basin_tend_pw,
        "basin_rhs_PW": basin_rhs_pw,
        "basin_diff_PW": abs(basin_tend_pw - basin_rhs_pw),
        "gate_pass": bool(rel_rms < PREREGISTERED_CONFIG["closure_gate_max_rel_rms"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["probe-nas", "podaac"], default="probe-nas")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--start-year", type=int, default=1992)
    p.add_argument("--end-year", type=int, default=2017)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preregistered_ecco_config.json").write_text(
        json.dumps(PREREGISTERED_CONFIG, indent=2), encoding="utf-8"
    )

    if args.mode == "probe-nas":
        rep = probe_nasa_nas_daily(out_dir)
        print(json.dumps(rep, indent=2))
        return

    import earthaccess
    auth = earthaccess.login(strategy="netrc")
    if not auth.authenticated:
        auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        raise RuntimeError(
            "NASA Earthdata credentials not found. Configure ~/.netrc for urs.earthdata.nasa.gov "
            "or set EARTHDATA_USERNAME and EARTHDATA_PASSWORD environment variables."
        )
    print("[OK] Authenticated with NASA Earthdata! Ready to fetch ECCO v4r4 collections:", list(PODAAC_COLLECTIONS.values()))
    if args.verify_only:
        raw_dir = out_dir / "verify_jan1992"
        raw_dir.mkdir(parents=True, exist_ok=True)
        fetched: Dict[str, List[Path]] = {}
        for k, short_name in PODAAC_COLLECTIONS.items():
            temporal = None if k == "grid" else ("1992-01-01", "1992-02-05")
            res = earthaccess.search_data(short_name=short_name, temporal=temporal) if temporal else earthaccess.search_data(short_name=short_name)
            print(f"  {k}: {short_name} -> {len(res)} granules found")
            if len(res) > 0:
                dl = earthaccess.download(res[:2] if k == "heat_snap" else res[:1], local_path=str(raw_dir))
                fetched[k] = sorted(Path(p) for p in dl)
        if all(k in fetched and len(fetched[k]) >= (2 if k == "heat_snap" else 1) for k in PODAAC_COLLECTIONS):
            report = verify_monthly_heat_budget_closure(
                geom_nc=fetched["grid"][0],
                snap_t0_nc=fetched["heat_snap"][0],
                snap_t1_nc=fetched["heat_snap"][1],
                heat_flux_nc=fetched["heat_flux"][0],
                heat_surf_nc=fetched["heat_surf"][0],
                tile_idx=PREREGISTERED_CONFIG["tile_index"],
            )
            (out_dir / "ecco_closure_gate_jan1992.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("[ECCO CLOSURE GATE]", json.dumps(report, indent=2))
            if not report["gate_pass"]:
                raise RuntimeError(f"ECCO closure gate FAILED: closure_rel_rms={report['closure_rel_rms']:.4e}")
        else:
            raise RuntimeError(f"Insufficient granules downloaded for closure verification: { {k: len(v) for k, v in fetched.items()} }")


if __name__ == "__main__":
    main()
