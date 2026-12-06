"""Dual Spatiotemporal Official Causal PDEBench 2D v5.0 Attribution Runner:
  1. `2D_rdb` (`2D_rdb_NA_NA.h5`): Closed 2D Shallow-Water Radial Dam-Break (1-ch, exact 2D mass
     conservation, 81 SHA-256 deduplicated radii -> train=37, val=8, id=12, ood_init_tail=24,
     paired early & late OOD-Time / OOD-Joint horizons, 32x32 -> 128x128 zero-shot super-res).
  2. `2D_diffreact` (`2D_diff-react_NA_NA.h5`): Open 2-Channel Nonlinear FitzHugh-Nagumo
     Reaction-Diffusion Waves & Spirals (1,000 unique 2-ch trajectories, SHA-256 deduplicated ->
     train=500, val=100, id=150, ood_init_tail=150 by t=0 spatial gradient-energy tail, paired
     early & late OOD-Time / OOD-Joint horizons, 32x32 -> 128x128 zero-shot super-res!).

Replaces v4.0's misaligned elliptic Darcy task with a genuine nonlinear spatiotemporal 2D PDE
featuring moving curved reaction fronts & spiral waves! Includes:
  - Equal-constraint external controls (`FNO2D_PriorResidual_MeanProj`, `Transolver2D_PriorResidual_MeanProj`)
  - Registration-specific external control (`DiffeoFNO2D_PriorResidual`)
  - All 6 cleanly isolated 2D ablations (`Abl2D_GlobalScalarGate`, `Abl2D_StateMeanProj`,
    `Abl2D_FixedLambda1`, `Abl2D_StaticDistGate`, `Abl2D_wo_Warp`, `Abl2D_wo_CosAlign`)
  - Quiet-Zone vs Wavefront-Zone localized RMSE + exact compute/latency profiling!
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_no import audit_gate_reliability
from core_no.train_v5 import train_one_model_2d_v5, benchmark_inference_latency
from pdebench_official.run_pdebench_2d_v33 import (
    build_causal_2d_inputs,
    coarsen_2d,
    crossfit_2d_prior,
    fingerprint,
    load_2d_rdb,
    paired_ci_2d,
    solve_2d_wave_prior,
    tamper_audit_2d,
    trajectory_metrics_2d,
)
from run_local_icml_benchmarks import source_digests, digest

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_2D_V50_CLOSED = (
    "PurePhysics2D",
    "CoReNO2D",
    "CoReNO2D_CoarseInterp",
    "DiffeoFNO2D_PriorResidual",
    "FNO2D_PriorResidual_MeanProj",
    "Transolver2D_PriorResidual_MeanProj",
    "FNO2D_PriorResidual",
    "FNO2D_PriorResidual_FineGrid",
    "Transolver2D_PriorResidual",
    "APHYNITY2D_FullPrior",
    "DeepONet2D_PriorResidual",
    "Abl2D_GlobalScalarGate",
    "Abl2D_StateMeanProj",
    "Abl2D_FixedLambda1",
    "Abl2D_StaticDistGate",
    "Abl2D_wo_Warp",
    "Abl2D_wo_CosAlign",
)

MODELS_2D_V50_OPEN = tuple(m for m in MODELS_2D_V50_CLOSED if not m.endswith("_MeanProj"))


def save_2d_v50_report(path: Path, report: dict):
    path = Path(path)
    if "v50" not in path.stem or path.is_symlink():
        raise ValueError("Expected a dedicated v50 output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8", suffix=".v50.tmp")
    try:
        with tmp:
            json.dump(report, tmp, allow_nan=False)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def zone_localized_metrics_2d(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Quiet-Zone (bottom-50% |grad u|) vs Wavefront-Zone (top-20% |grad u|) 2D RMSE."""
    # pred, truth: (N, T, C, H, W) or (N, T, H, W)
    p = pred.astype(np.float64)
    y = truth.astype(np.float64)
    err2 = (p - y) ** 2
    gx = np.gradient(y, axis=-1)
    gy = np.gradient(y, axis=-2)
    gmag = np.sqrt(gx ** 2 + gy ** 2)
    q50 = np.quantile(gmag, 0.50, axis=(-2, -1), keepdims=True)
    q80 = np.quantile(gmag, 0.80, axis=(-2, -1), keepdims=True)
    qm = gmag <= q50
    sm = gmag >= q80
    return dict(
        quiet_zone_rmse=float(np.sqrt(err2[qm].mean())) if qm.any() else 0.0,
        shock_zone_rmse=float(np.sqrt(err2[sm].mean())) if sm.any() else 0.0,
    )


def trajectory_metrics_2d_mc(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Multi-channel (N, T, C, H, W) or single-channel (N, T, H, W) 2D trajectory metrics."""
    if pred.ndim == 4:
        tm = trajectory_metrics_2d(pred, truth)
        tm["summary"].update(zone_localized_metrics_2d(pred, truth))
        return tm
    # Multi-channel (N, T, C, H, W): evaluate space-time RMSE, nRMSE, moment_mae, cvar10 across all channels
    err = pred.astype(np.float64) - truth.astype(np.float64)
    step = np.sqrt(np.mean(err ** 2, axis=(-3, -2, -1)))           # (N, T)
    norm = np.sqrt(np.mean(truth.astype(np.float64) ** 2, axis=(-3, -2, -1)))
    rel = np.divide(step, norm, out=np.full_like(step, np.nan), where=norm > 0)
    moment = np.abs(err.mean(axis=(-2, -1))).mean(axis=(-2, -1))   # (N,) mean channel mass error
    rms = np.sqrt(np.mean(step ** 2, axis=1))                      # (N,)
    k = max(1, int(np.ceil(0.1 * len(rms))))
    cutoff = np.partition(rms, len(rms) - k)[-k]
    w = (rms > cutoff).astype(float)
    tied = rms == cutoff
    w[tied] = (k - w.sum()) / tied.sum()
    METRICS = ("space_time_rmse", "per_step_rmse", "nRMSE", "moment_mae", "cvar10_rmse")
    rows = (rms, step.mean(1), rel.mean(1), moment, rms * w * len(rms) / k)
    per = {key: [float(v) if np.isfinite(v) else None for v in x] for key, x in zip(METRICS, rows)}
    summary = {key: float(x.mean()) if np.isfinite(x).all() else None for key, x in zip(METRICS, rows)}
    summary.update(zone_localized_metrics_2d(pred, truth))
    return dict(per_trajectory=per, summary=summary, zero_norm_frames=int((norm == 0).sum()))


# ------------------------------------------------------------------------------
# 2D FitzHugh-Nagumo Reaction-Diffusion (`2D_diff-react_NA_NA.h5`) Causal Loader & Prior
# ------------------------------------------------------------------------------

def solve_2d_diffreact_prior(u0_c: np.ndarray, t_vals: np.ndarray, du: float, dv: float, decay: float) -> np.ndarray:
    """Strictly causal 2D Neumann DCT-II linear diffusion-decay physical prior for 2-ch Diff-React:
         du_c/dt = D_c * Delta u_c - decay * u_c   (c in {0, 1}, homogeneous Neumann BCs).
    Runs in ~0.05s via 2D DCT-II on coarse 32x32 IC u0_c (N, 2, H, W)!
    Misspecified intentionally (drops nonlinear cubic FitzHugh-Nagumo coupling u - u^3 - v),
    leaving rich nonlinear curved spiral/wavefront dynamics for CoReNO2D to register & correct!
    """
    from scipy.fft import dctn, idctn
    N, C, H, W = u0_c.shape
    ky = np.arange(H, dtype=np.float64)
    kx = np.arange(W, dtype=np.float64)
    lam_y = 4.0 * (H ** 2) * (np.sin(np.pi * ky / (2.0 * H)) ** 2)
    lam_x = 4.0 * (W ** 2) * (np.sin(np.pi * kx / (2.0 * W)) ** 2)
    eig = lam_y[:, None] + lam_x[None, :]  # (H, W)
    t_b = (t_vals - t_vals[0]).astype(np.float64)  # (T,)
    out = np.empty((N, len(t_b), C, H, W), dtype=np.float32)
    D_vec = (float(du), float(dv))
    for c in range(C):
        u_hat = dctn(u0_c[:, c].astype(np.float64), type=2, norm="ortho", axes=(-2, -1))  # (N, H, W)
        mult = np.exp(-(D_vec[c] * eig[None, :, :] + float(decay)) * t_b[:, None, None])  # (T, H, W)
        spec = u_hat[:, None, :, :] * mult[None, :, :, :]
        out[:, :, c] = idctn(spec, type=2, norm="ortho", axes=(-2, -1)).astype(np.float32)
    return out


def fit_2d_diffreact_prior_cfg(u0_c: np.ndarray, y_c: np.ndarray, t_vals: np.ndarray) -> Tuple[float, float, float]:
    best = (float("inf"), 1e-3, 5e-3, 0.05)
    for du in (2e-4, 1e-3, 3e-3, 8e-3):
        for dv in (5e-4, 2e-3, 6e-3, 1.5e-2):
            for dec in (0.0, 0.05, 0.15, 0.35):
                pred = solve_2d_diffreact_prior(u0_c, t_vals, du, dv, dec)
                mse = float(np.mean((pred - y_c) ** 2))
                if mse < best[0]:
                    best = (mse, du, dv, dec)
    return best[1], best[2], best[3]


def crossfit_2d_diffreact_prior(u0_tr: np.ndarray, y_tr: np.ndarray, t_vals: np.ndarray, ids: np.ndarray, n_folds: int = 4):
    order = np.argsort(u0_tr.std(axis=(1, 2, 3)))
    folds = [order[k::n_folds] for k in range(n_folds)]
    oof = np.empty_like(y_tr)
    audit = []
    for k in range(n_folds):
        held = np.sort(folds[k])
        fit = np.sort(np.concatenate([folds[j] for j in range(n_folds) if j != k]))
        assert set(ids[fit]).isdisjoint(set(ids[held]))
        cfg = fit_2d_diffreact_prior_cfg(u0_tr[fit], y_tr[fit], t_vals)
        oof[held] = solve_2d_diffreact_prior(u0_tr[held], t_vals, *cfg)
        audit.append(dict(fold=k, n_fit=len(fit), n_held=len(held), cfg=list(cfg),
                          oof_rmse=float(np.sqrt(np.mean((oof[held] - y_tr[held]) ** 2)))))
    full_cfg = fit_2d_diffreact_prior_cfg(u0_tr, y_tr, t_vals)
    return oof, audit, full_cfg


def build_causal_2d_diffreact_inputs(u0_c: np.ndarray, prior_c: np.ndarray, t_vals: np.ndarray) -> Dict[str, np.ndarray]:
    """Strictly causal 2-channel 2D inputs from coarse 32x32 IC and time t only."""
    # u0_c: (N, 2, H, W), prior_c: (N, T, 2, H, W)
    N, T, C, H, W = prior_c.shape
    u0_rep = np.repeat(u0_c[:, None], T, axis=1).reshape(N * T, C, H, W)
    p = prior_c.reshape(N * T, C, H, W)
    dx0 = np.gradient(p[:, 0:1], 1.0 / (W - 1), axis=-1)
    dy0 = np.gradient(p[:, 0:1], 1.0 / (H - 1), axis=-2)
    gmag = np.sqrt(dx0 ** 2 + dy0 ** 2)
    phys = np.concatenate([p, dx0 * 0.1, dy0 * 0.1, gmag * 0.1], axis=1).astype(np.float32)  # (N*T, 5, H, W)

    t_rep = np.tile(t_vals[None, :], (N, 1)).reshape(N * T, 1)
    u0_m = u0_rep.mean(axis=(2, 3))    # (N*T, 2)
    u0_s = u0_rep.std(axis=(2, 3))     # (N*T, 2)
    u0_g = np.sqrt(np.gradient(u0_rep[:, 0], axis=-1) ** 2 + np.gradient(u0_rep[:, 0], axis=-2) ** 2).mean(axis=(1, 2), keepdims=False)[:, None]
    p_s = p.std(axis=(2, 3))           # (N*T, 2)
    static = np.concatenate([t_rep, u0_m, u0_s, u0_g, p_s], axis=1).astype(np.float32)
    sup = np.concatenate([u0_m, u0_s, u0_g, t_rep], axis=1).astype(np.float32)
    return dict(u0=u0_rep.astype(np.float32), phys=phys, static=static, sup=sup)


def tamper_audit_2d_diffreact(raw_traj: np.ndarray, t_arr: np.ndarray, cfg) -> Dict[str, float]:
    """Verify zero future-frame leakage on 2-ch Diff-React (mutating t>=1 changes inputs by 0.0)."""
    # raw_traj: (T+1, 2, 128, 128)
    changed = raw_traj.copy()
    changed[1:] = np.random.default_rng(2026).normal(100.0, 10.0, size=changed[1:].shape)
    feats = []
    for arr in (raw_traj, changed):
        u0_c = coarsen_2d(arr[0:1], 32)
        p_c = solve_2d_diffreact_prior(u0_c, t_arr, *cfg)
        feats.append(build_causal_2d_diffreact_inputs(u0_c, p_c, t_arr))
    diffs = {k: float(np.abs(feats[0][k] - feats[1][k]).max()) for k in feats[0]}
    if max(diffs.values()) != 0.0:
        raise ValueError(f"Future-frame tampering altered 2D Diff-React forward inputs: {diffs}")
    return diffs


def load_2d_diffreact(h5_path: Path, sizes=(500, 100, 150, 150), seed: int = 202605):
    """Load Official PDEBench 2D_diff-react_NA_NA.h5 (1,000 2-ch 128x128 nonlinear spiral/wave trajectories)
    with strict dual-resolution SHA-256 deduplication and t=0 gradient-energy tail OOD split!
    """
    with h5py.File(h5_path, "r") as f:
        keys = sorted(k for k in f.keys() if k.isdigit())
        t_grid = np.asarray(f[keys[0]]["grid"]["t"], dtype=np.float32)
        seen_s, seen_c = set(), set()
        uniq_idx, shas, cshas, energies = [], [], [], []
        for idx, k in enumerate(keys):
            ic_hwc = np.asarray(f[k]["data"][0], dtype=np.float32)  # (128, 128, 2)
            ic = np.transpose(ic_hwc, (2, 0, 1))                    # (2, 128, 128)
            s = fingerprint(ic)
            cs = fingerprint(coarsen_2d(ic[None], 32)[0])
            if s in seen_s or cs in seen_c:
                continue
            seen_s.add(s); seen_c.add(cs)
            uniq_idx.append(idx); shas.append(s); cshas.append(cs)
            gx = np.gradient(ic[0], axis=-1); gy = np.gradient(ic[0], axis=-2)
            energies.append(float(np.sqrt(gx ** 2 + gy ** 2).mean()))

    n_raw, n_uniq = len(keys), len(uniq_idx)
    n_tr, n_va, n_id, n_ood = sizes
    assert n_tr + n_va + n_id + n_ood <= n_uniq, (sizes, n_uniq)
    en = np.array(energies, dtype=np.float64)
    order = np.argsort(en, kind="stable")
    half = n_ood // 2
    ood_u = np.concatenate([order[:half], order[n_uniq - (n_ood - half):]])
    center_u = order[half : n_uniq - (n_ood - half)]
    lo_b, hi_b = float(en[center_u[0]]), float(en[center_u[-1]])
    rng = np.random.default_rng(seed)
    cperm = rng.permutation(center_u)
    u_groups = dict(
        train=[int(i) for i in cperm[:n_tr]],
        val=[int(i) for i in cperm[n_tr : n_tr + n_va]],
        id=[int(i) for i in cperm[n_tr + n_va : n_tr + n_va + n_id]],
        ood_init_tail=[int(i) for i in ood_u],
    )
    groups = {r: [int(uniq_idx[i]) for i in idxs] for r, idxs in u_groups.items()}
    role_shas = {r: [shas[i] for i in idxs] for r, idxs in u_groups.items()}
    role_cshas = {r: [cshas[i] for i in idxs] for r, idxs in u_groups.items()}
    all_s = [s for v in role_shas.values() for s in v]
    all_c = [s for v in role_cshas.values() for s in v]
    assert len(set(all_s)) == len(all_s) and len(set(all_c)) == len(all_c)

    early_ti = np.array([8, 16, 24, 32, 40, 48], dtype=int)
    late_ti = np.array([58, 66, 74, 82, 90, 98], dtype=int)
    all_t = np.concatenate([early_ti, late_ti])

    raw_by_role = {}
    with h5py.File(h5_path, "r") as f:
        for role, idxs in groups.items():
            ti_sel = early_ti if role in ("train", "val") else all_t
            arr = np.empty((len(idxs), len(ti_sel) + 1, 2, 128, 128), dtype=np.float32)
            for j, idx in enumerate(idxs):
                d = f[keys[idx]]["data"]
                arr[j, 0] = np.transpose(np.asarray(d[0], dtype=np.float32), (2, 0, 1))
                for m, tt in enumerate(ti_sel):
                    arr[j, m + 1] = np.transpose(np.asarray(d[int(tt)], dtype=np.float32), (2, 0, 1))
            raw_by_role[role] = arr

    return dict(
        keys=keys, t_grid=t_grid, early_ti=early_ti, late_ti=late_ti,
        groups=groups, role_shas=role_shas, role_cshas=role_cshas,
        raw_by_role=raw_by_role, design_quantiles=[lo_b, hi_b],
        deduplication=dict(
            raw_trajectories=n_raw, unique_trajectories=n_uniq,
            duplicates_removed=n_raw - n_uniq,
            split_sizes={r: len(v) for r, v in groups.items()},
        ),
    )


@torch.no_grad()
def predict_2d_v50(model, inp: Dict[str, torch.Tensor], shape_32: tuple, shape_128: tuple, *,
                   coarse_interp_only: bool = False, batch_size: int = 64, return_gate: bool = False):
    model.eval()
    M = inp["u0_grid"].shape[0]
    p32, p128, lams, d2s = [], [], [], []
    for k in range(0, M, batch_size):
        sl = slice(k, min(M, k + batch_size))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                inp["u0_grid"][sl], inp["phys_grid"][sl], inp["static_inv"][sl], inp["support_vec"][sl],
                query_shape=(128, 128), coarse_interp_only=coarse_interp_only,
            )
        p32.append(out["u_grid"].float().cpu().numpy())
        p128.append(out["u_query"].float().cpu().numpy())
        if return_gate and "lambda_sup" in out:
            lams.append(out["lambda_sup"].float().cpu().numpy())
            if hasattr(model, "support_gate") and model.support_gate._fitted:
                d2s.append(model.support_gate.mahalanobis_sq(inp["support_vec"][sl]).flatten().float().cpu().numpy())
    u32 = np.concatenate(p32, axis=0).reshape(shape_32)
    u128 = np.concatenate(p128, axis=0).reshape(shape_128)
    gate = (np.concatenate(lams), np.concatenate(d2s)) if (return_gate and lams and d2s) else None
    return u32, u128, gate


def _pack_2d_tensors(inp: dict, y_c: np.ndarray) -> Dict[str, torch.Tensor]:
    # y_c: (N, T, H, W) or (N, T, C, H, W)
    if y_c.ndim == 4:
        N, T, H, W = y_c.shape
        y_t = y_c.reshape(N * T, 1, H, W)
    else:
        N, T, C, H, W = y_c.shape
        y_t = y_c.reshape(N * T, C, H, W)
    return {
        "u0_grid": torch.tensor(inp["u0"], device=device, dtype=torch.float32),
        "phys_grid": torch.tensor(inp["phys"], device=device, dtype=torch.float32),
        "static_inv": torch.tensor(inp["static"], device=device, dtype=torch.float32),
        "support_vec": torch.tensor(inp["sup"], device=device, dtype=torch.float32),
        "y_grid": torch.tensor(y_t, device=device, dtype=torch.float32),
    }


def run_2d_task_v50(task: str, h5_path: Path, seeds: List[int], n_steps: int, batch_size: int, n_boot: int = 10000) -> dict:
    assert task in ("2D_rdb", "2D_diffreact")
    is_rdb = (task == "2D_rdb")
    dd = load_2d_rdb(h5_path) if is_rdb else load_2d_diffreact(h5_path)
    t_grid, early_ti, late_ti = dd["t_grid"], dd["early_ti"], dd["late_ti"]
    t_early, t_late = t_grid[early_ti], t_grid[late_ti]
    n_e = len(early_ti)

    tr_raw, va_raw = dd["raw_by_role"]["train"], dd["raw_by_role"]["val"]
    tr_ic, tr_y = coarsen_2d(tr_raw[:, 0], 32), coarsen_2d(tr_raw[:, 1:], 32)
    va_ic, va_y = coarsen_2d(va_raw[:, 0], 32), coarsen_2d(va_raw[:, 1:], 32)

    if is_rdb:
        oof_p, oof_audit, full_cfg = crossfit_2d_prior(tr_ic, tr_y, t_early, np.array(dd["groups"]["train"]))
        tamper = tamper_audit_2d(tr_raw[0], t_early, full_cfg)
        va_p = solve_2d_wave_prior(va_ic, t_early, *full_cfg)
        tr_inp = build_causal_2d_inputs(tr_ic, oof_p, t_early)
        va_inp = build_causal_2d_inputs(va_ic, va_p, t_early)
        meta = dict(u_scale=1.0, u_shift=1.0, M_mean=2.0, M_shape=4.0, conserved_zero_moment=True, periodic_domain=False, huber_beta=0.1, calibrate_gate=True)
        models = MODELS_2D_V50_CLOSED
    else:
        oof_p, oof_audit, full_cfg = crossfit_2d_diffreact_prior(tr_ic, tr_y, t_early, np.array(dd["groups"]["train"]))
        tamper = tamper_audit_2d_diffreact(tr_raw[0], t_early, full_cfg)
        va_p = solve_2d_diffreact_prior(va_ic, t_early, *full_cfg)
        tr_inp = build_causal_2d_diffreact_inputs(tr_ic, oof_p, t_early)
        va_inp = build_causal_2d_diffreact_inputs(va_ic, va_p, t_early)
        meta = dict(u_scale=1.0, u_shift=0.0, M_mean=2.5, M_shape=4.0, conserved_zero_moment=False, periodic_domain=False, huber_beta=0.1, calibrate_gate=True)
        models = MODELS_2D_V50_OPEN

    tr_d, va_d = _pack_2d_tensors(tr_inp, tr_y), _pack_2d_tensors(va_inp, va_y)

    # Build held-out splits: id, ood_init_tail (early), ood_time_extrap (id late), ood_joint (tail late)
    held_specs = [
        ("id", "id", slice(1, 1 + n_e), t_early),
        ("ood_init_tail", "ood_init_tail", slice(1, 1 + n_e), t_early),
        ("ood_time_extrap", "id", slice(1 + n_e, None), t_late),
        ("ood_joint", "ood_init_tail", slice(1 + n_e, None), t_late),
    ]
    held_d, held_y32, held_y128, held_p32, held_p128, held_shas = {}, {}, {}, {}, {}, {}
    for hname, src, sl, tv in held_specs:
        raw = dd["raw_by_role"][src]
        ic32 = coarsen_2d(raw[:, 0], 32)
        y128 = raw[:, sl]
        y32 = coarsen_2d(y128, 32)
        p32 = solve_2d_wave_prior(ic32, tv, *full_cfg) if is_rdb else solve_2d_diffreact_prior(ic32, tv, *full_cfg)
        inp = build_causal_2d_inputs(ic32, p32, tv) if is_rdb else build_causal_2d_diffreact_inputs(ic32, p32, tv)
        held_d[hname] = _pack_2d_tensors(inp, y32)
        held_y32[hname] = y32
        held_y128[hname] = y128
        held_p32[hname] = p32
        # Bilinear coarse prior upsample for PurePhysics2D 128x128 reference
        pt = torch.tensor(p32, dtype=torch.float32)
        if is_rdb:
            N, T, H, W = pt.shape
            p128 = torch.nn.functional.interpolate(pt.view(N * T, 1, H, W), size=(128, 128), mode="bilinear", align_corners=False).view(N, T, 128, 128).numpy()
        else:
            N, T, C, H, W = pt.shape
            p128 = torch.nn.functional.interpolate(pt.view(N * T, C, H, W), size=(128, 128), mode="bilinear", align_corners=False).view(N, T, C, 128, 128).numpy()
        held_p128[hname] = p128
        held_shas[hname] = dd["role_shas"][src]

    report = dict(
        task=task,
        conserved=is_rdb,
        deduplication=dd["deduplication"],
        design_quantiles=dd["design_quantiles"],
        stage1_oof=oof_audit,
        full_prior_cfg=list(full_cfg),
        tamper_max_diff=max(tamper.values()),
        tamper_by_input=tamper,
        models={},
        paired_ci95={},
    )
    held_keys = [h[0] for h in held_specs]
    sample_args = (va_d["u0_grid"][:32], va_d["phys_grid"][:32], va_d["static_inv"][:32], va_d["support_vec"][:32])
    sample_kw = {"query_shape": (128, 128)}

    families = {}
    for m in models:
        base = "CoReNO2D" if m == "CoReNO2D_CoarseInterp" else m
        if m == "FNO2D_PriorResidual" and "FNO2D_PriorResidual_FineGrid" in models:
            base = "FNO2D_PriorResidual_FineGrid"
        families.setdefault(base, []).append(m)

    for base, variants in families.items():
        run_seeds = seeds[:1] if base == "PurePhysics2D" else seeds
        sums = {m: {k: [np.zeros_like(held_y32[k], dtype="f8"), np.zeros_like(held_y128[k], dtype="f8")] for k in held_keys} for m in variants}
        prof_info = dict(parameters=0, trainable_parameters=0, latency_ms_per_batch=0.0, train_sec_mean=0.0)
        train_secs = []
        for m in variants:
            report["models"][m] = dict(
                training_model=base, parameters=0, trainable_parameters=0, latency_ms_per_batch=0.0,
                train_sec_mean=0.0, per_seed={}, ensemble={}, validation={}, gate_reliability={},
            )
        for seed in run_seeds:
            if base == "PurePhysics2D":
                mdl = None
            else:
                mdl = train_one_model_2d_v5(
                    base, meta, tr_d, va_d, seed=seed, n_steps=n_steps, batch_size=batch_size, lr=1.5e-3, d=48, device=device
                )
                train_secs.append(float(mdl.validation.get("train_sec", 0.0)))
                if seed == run_seeds[0]:
                    prof_info = benchmark_inference_latency(mdl, sample_args, sample_kw)
            for k in held_keys:
                for m in variants:
                    row = report["models"][m]
                    row.update(**prof_info)
                    if mdl is not None:
                        row["validation"][seed] = mdl.validation
                    if base == "PurePhysics2D":
                        u32, u128, gate = held_p32[k], held_p128[k], None
                    else:
                        if base == "FNO2D_PriorResidual_FineGrid":
                            mdl.fine_grid = (m == "FNO2D_PriorResidual_FineGrid")
                        u32, u128, gate = predict_2d_v50(
                            mdl, held_d[k], held_y32[k].shape, held_y128[k].shape,
                            coarse_interp_only=(m == "CoReNO2D_CoarseInterp"),
                            return_gate=(m == "CoReNO2D"),
                        )
                    sums[m][k][0] += u32
                    sums[m][k][1] += u128
                    sc = row["per_seed"].setdefault(seed, {}).setdefault(k, {})
                    sc["32"] = trajectory_metrics_2d_mc(u32, held_y32[k])
                    sc["128"] = trajectory_metrics_2d_mc(u128, held_y128[k])
                    if gate is not None:
                        lam, d2 = gate
                        N_h, T_h = held_y32[k].shape[0], held_y32[k].shape[1]
                        e_p = np.sqrt(np.mean((held_p128[k] - held_y128[k]) ** 2, axis=tuple(range(2, held_y128[k].ndim)))).ravel()
                        e_m = np.sqrt(np.mean((u128 - held_y128[k]) ** 2, axis=tuple(range(2, u128.ndim)))).ravel()
                        ents = np.repeat(held_shas[k], T_h)
                        row["gate_reliability"].setdefault(seed, {})[k] = audit_gate_reliability(lam, e_p, e_m, d2, ents)
        t_mean = round(float(np.mean(train_secs)) if train_secs else 0.0, 2)
        for m in variants:
            report["models"][m]["train_sec_mean"] = t_mean
            for k in held_keys:
                report["models"][m]["ensemble"][k] = {
                    "32": trajectory_metrics_2d_mc(sums[m][k][0] / len(run_seeds), held_y32[k]),
                    "128": trajectory_metrics_2d_mc(sums[m][k][1] / len(run_seeds), held_y128[k]),
                }
            s128 = report["models"][m]["ensemble"]["ood_joint"]["128"]["summary"]
            s32 = report["models"][m]["ensemble"]["ood_joint"]["32"]["summary"]
            print(
                f"  [2D v5.0 {task}] {m:36s} | OOD-Joint: 32={s32['space_time_rmse']:.5f} "
                f"128={s128['space_time_rmse']:.5f} Mom128={s128['moment_mae']:.2e} "
                f"Quiet128={s128['quiet_zone_rmse']:.5f}",
                flush=True,
            )

    if "CoReNO2D" in models:
        for m in models:
            if m == "CoReNO2D":
                continue
            for tag in ["ensemble", *seeds]:
                def _sc(name):
                    r = report["models"][name]
                    return r["ensemble"] if tag == "ensemble" else r["per_seed"][seeds[0] if name == "PurePhysics2D" else tag]
                a, b = _sc("CoReNO2D"), _sc(m)
                report["paired_ci95"].setdefault(m, {})[tag] = {
                    k: {res: paired_ci_2d(a[k][res], b[k][res], n_boot) for res in ("32", "128")} for k in held_keys
                }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=("2D_rdb", "2D_diffreact"))
    p.add_argument("--h5_path", type=Path, required=True)
    p.add_argument("--seeds", default="13,29,47")
    p.add_argument("--n_steps", type=int, default=1400)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--out_json", type=Path, required=True)
    a = p.parse_args()

    seeds = list(map(int, a.seeds.split(",")))
    report = dict(
        version="5.0",
        status="in_progress",
        seeds=seeds,
        n_steps=a.n_steps,
        batch_size=a.batch_size,
        source_sha256={**source_digests(), Path(__file__).name: digest(__file__)},
        n_resamples=10000,
        bootstrap_unit="paired IC",
        contrast="CoReNO2D minus comparator",
        benchmarks={},
    )
    if a.out_json.is_file():
        prev = json.loads(a.out_json.read_text(encoding="utf-8"))
        report["benchmarks"].update(prev.get("benchmarks", {}))

    print(f"\n================ 2D PDEBENCH v5.0: {a.task} ================", flush=True)
    report["benchmarks"][a.task] = run_2d_task_v50(a.task, a.h5_path, seeds, a.n_steps, a.batch_size, 10000)
    report["status"] = "complete"
    save_2d_v50_report(a.out_json, report)
    print(f"[OK] Saved 2D PDEBench v5.0 report ({a.task}) -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
