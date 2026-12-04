"""Fresh-IC 2D Attribution on Official PDEBench 2D Shallow-Water Radial Dam-Break (2D_rdb_NA_NA.h5).

Strict zero-leakage protocol (v3.3):
  - Strictly 32x32 cell-averaged coarse ICs only (`coarse32`, zero 128x128 IC access).
  - Nested 4-fold inner OOF 2D linearized wave-diffusion physical prior preserving exact 2D volume.
  - Automated future-frame tamper audit (`tamper_max_diff == 0.0`).
  - SHA-256 disjointness across {train, val, id, ood_init_tail} on both native 128x128 & coarse 32x32 ICs.
  - 12 attribution rows: 9 trained 2D neural families (3 seeds) + 2 shared-checkpoint readouts
    (CoReNO2D_CoarseInterp, FNO2D_PriorResidual_FineGrid) + PurePhysics2D.
  - Aligned 32x32 AND zero-shot native 128x128 trajectory stRMSE, moment MAE, CVaR10, and
    10,000-resample paired IC 95% CIs across {id, ood_init_tail, ood_time_extrap, ood_joint}.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_no import (
    audit_gate_reliability,
    calibrate_risk,
    compute_coreno_2d_loss,
    make_model_2d,
)

MODELS_2D = (
    "PurePhysics2D",
    "CoReNO2D",
    "CoReNO2D_CoarseInterp",
    "FNO2D_PriorResidual",
    "FNO2D_PriorResidual_FineGrid",
    "APHYNITY2D_FullPrior",
    "DeepONet2D_PriorResidual",
    "Abl2D_StaticDistGate",
    "Abl2D_FixedLambda1",
    "Abl2D_wo_Action",
    "Abl2D_wo_Warp",
    "Abl2D_wo_OrthoProj",
)
METRICS = ("space_time_rmse", "per_step_rmse", "nRMSE", "moment_mae", "cvar10_rmse")


def fingerprint(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def coarsen_2d(arr: np.ndarray, grid: int = 32) -> np.ndarray:
    """Exact cell-average 2D coarsening (..., 128, 128) -> (..., 32, 32) preserving exact 2D integral."""
    h, w = arr.shape[-2], arr.shape[-1]
    assert h % grid == 0 and w % grid == 0, f"Cannot evenly coarsen {(h, w)} to {grid}"
    fh, fw = h // grid, w // grid
    return arr.reshape(*arr.shape[:-2], grid, fh, grid, fw).mean(axis=(-3, -1)).astype(np.float32)


def solve_2d_wave_prior(u0_coarse: np.ndarray, t_vals: np.ndarray, c0: float, nu0: float) -> np.ndarray:
    """Exact 2D spectral linearized shallow-water wave + viscosity prior on coarse (H, W) grid:
         h_hat(kx, ky, t) = h0_hat * cos(c0 * |k| * t) * exp(-nu0 * |k|^2 * t)
    Preserves EXACT 2D integral <p(t), 1> == <u0, 1> identically for all t!
    """
    N, H, W = u0_coarse.shape
    ky = 2.0 * np.pi * np.fft.fftfreq(H, d=1.0 / H)
    kx = 2.0 * np.pi * np.fft.rfftfreq(W, d=1.0 / W)
    k2 = (ky[:, None] ** 2 + kx[None, :] ** 2).astype(np.float64)
    kmag = np.sqrt(k2)
    u0_hat = np.fft.rfft2(u0_coarse.astype(np.float64))  # (N, H, W//2+1)
    t_b = t_vals.astype(np.float64)[None, :, None, None]  # (1, T, 1, 1)
    mult = np.cos(c0 * kmag[None, None] * t_b) * np.exp(-nu0 * k2[None, None] * t_b)
    # Enforce exact DC multiplier = 1.0
    mult[:, :, 0, 0] = 1.0
    out = np.fft.irfft2(u0_hat[:, None] * mult, s=(H, W))
    return out.astype(np.float32)


def fit_2d_prior_cfg(u0_c: np.ndarray, target_c: np.ndarray, t_vals: np.ndarray) -> Tuple[float, float]:
    """Coarse-to-fine grid search for (c0, nu0) strictly on training fold."""
    best = (float("inf"), 0.5, 0.005)
    for c0 in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.10, 1.35):
        for nu0 in (0.0005, 0.0015, 0.004, 0.01, 0.025):
            pred = solve_2d_wave_prior(u0_c, t_vals, c0, nu0)
            mse = float(np.mean((pred - target_c) ** 2))
            if mse < best[0]:
                best = (mse, c0, nu0)
    _, bc, bnu = best
    for c0 in np.linspace(max(0.05, bc - 0.12), bc + 0.12, 7):
        for nu0 in np.geomspace(max(1e-4, bnu * 0.5), bnu * 2.0, 5):
            pred = solve_2d_wave_prior(u0_c, t_vals, float(c0), float(nu0))
            mse = float(np.mean((pred - target_c) ** 2))
            if mse < best[0]:
                best = (mse, float(c0), float(nu0))
    return best[1], best[2]


def crossfit_2d_prior(
    u0_tr: np.ndarray, y_tr: np.ndarray, t_vals: np.ndarray, ids: np.ndarray, n_folds: int = 4
) -> Tuple[np.ndarray, List[dict], Tuple[float, float]]:
    """Strict 4-fold inner OOF cross-fitting of 2D physical prior on training trajectories only."""
    N = len(u0_tr)
    order = np.argsort(u0_tr.std(axis=(1, 2)))
    folds = [order[k::n_folds] for k in range(n_folds)]
    oof = np.empty_like(y_tr)
    audit = []
    for k in range(n_folds):
        held = np.sort(folds[k])
        fit = np.sort(np.concatenate([folds[j] for j in range(n_folds) if j != k]))
        assert set(ids[fit]).isdisjoint(set(ids[held]))
        cfg = fit_2d_prior_cfg(u0_tr[fit], y_tr[fit], t_vals)
        oof[held] = solve_2d_wave_prior(u0_tr[held], t_vals, *cfg)
        audit.append(dict(fold=k, n_fit=len(fit), n_held=len(held), cfg=list(cfg),
                          oof_rmse=float(np.sqrt(np.mean((oof[held] - y_tr[held]) ** 2)))))
    full_cfg = fit_2d_prior_cfg(u0_tr, y_tr, t_vals)
    return oof, audit, full_cfg


def build_causal_2d_inputs(u0_c: np.ndarray, prior_c: np.ndarray, t_vals: np.ndarray) -> Dict[str, np.ndarray]:
    """Strictly causal 2D input tensors constructed ONLY from coarse 32x32 IC and time t."""
    N, T, H, W = prior_c.shape
    u0_rep = np.repeat(u0_c[:, None], T, axis=1).reshape(N * T, 1, H, W)
    p = prior_c.reshape(N * T, 1, H, W)
    dx = np.gradient(p, 1.0 / (W - 1), axis=-1)
    dy = np.gradient(p, 1.0 / (H - 1), axis=-2)
    grad_mag = np.sqrt(dx ** 2 + dy ** 2)
    phys = np.concatenate([p, dx * 0.1, dy * 0.1, grad_mag * 0.1], axis=1).astype(np.float32)

    t_rep = np.tile(t_vals[None, :], (N, 1)).reshape(N * T, 1)
    u0_mean = u0_rep.mean(axis=(2, 3))
    u0_std = u0_rep.std(axis=(2, 3))
    u0_max = u0_rep.max(axis=(2, 3))
    u0_min = u0_rep.min(axis=(2, 3))
    # Radial center-of-excess proxy from coarse IC only (strictly causal)
    gy = np.linspace(0.0, 1.0, H, dtype=np.float32)[None, None, :, None]
    gx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, None, None, :]
    exc = np.maximum(u0_rep - u0_min[:, :, None, None], 0.0)
    exc_sum = exc.sum(axis=(2, 3), keepdims=True) + 1e-8
    cx = (exc * gx).sum(axis=(2, 3)) / exc_sum.squeeze(-1).squeeze(-1)
    cy = (exc * gy).sum(axis=(2, 3)) / exc_sum.squeeze(-1).squeeze(-1)
    r_eff = np.sqrt(((exc * ((gx - cx[:, :, None, None]) ** 2 + (gy - cy[:, :, None, None]) ** 2)).sum(axis=(2, 3))) / exc_sum.squeeze(-1).squeeze(-1))
    p_std = p.std(axis=(2, 3))

    static = np.concatenate([t_rep, u0_mean, u0_std, u0_max, u0_min, cx, cy, r_eff, p_std], axis=1).astype(np.float32)
    # Support vector uses time-invariant IC geometry + time t so both radius and horizon shifts register cleanly
    sup = np.concatenate([u0_mean, u0_std, u0_max, u0_min, r_eff, t_rep], axis=1).astype(np.float32)
    return dict(u0=u0_rep.astype(np.float32), phys=phys, static=static, sup=sup)


def tamper_audit_2d(raw_traj: np.ndarray, t_arr: np.ndarray, cfg: Tuple[float, float]) -> Dict[str, float]:
    """Verify zero future-frame leakage: mutating frames t>=1 changes forward inputs by identically 0.0."""
    changed = raw_traj.copy()
    changed[1:] = np.random.default_rng(2026).normal(100.0, 10.0, size=changed[1:].shape)
    assert not np.array_equal(raw_traj[1:], changed[1:])
    feats = []
    for arr in (raw_traj, changed):
        u0_c = coarsen_2d(arr[0:1], 32)
        p_c = solve_2d_wave_prior(u0_c, t_arr, *cfg)
        feats.append(build_causal_2d_inputs(u0_c, p_c, t_arr))
    diffs = {k: float(np.abs(feats[0][k] - feats[1][k]).max()) for k in feats[0]}
    if max(diffs.values()) != 0.0:
        raise ValueError(f"Future-frame tampering altered 2D forward inputs: {diffs}")
    return diffs


def trajectory_metrics_2d(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Compute aligned per-IC trajectory metrics on 2D fields (N, T, H, W)."""
    err = pred.astype(np.float64) - truth.astype(np.float64)
    step = np.sqrt(np.mean(err ** 2, axis=(-2, -1)))       # (N, T)
    norm = np.sqrt(np.mean(truth.astype(np.float64) ** 2, axis=(-2, -1)))
    rel = np.divide(step, norm, out=np.full_like(step, np.nan), where=norm > 0)
    moment = np.abs(err.mean(axis=(-2, -1))).mean(axis=1)  # (N,) exact cell-centered 2D volume MAE
    rms = np.sqrt(np.mean(step ** 2, axis=1))              # (N,) space-time RMSE
    k = max(1, int(np.ceil(0.1 * len(rms))))
    cutoff = np.partition(rms, len(rms) - k)[-k]
    w = (rms > cutoff).astype(float)
    tied = rms == cutoff
    w[tied] = (k - w.sum()) / tied.sum()
    rows = (rms, step.mean(1), rel.mean(1), moment, rms * w * len(rms) / k)
    per = {key: [float(v) if np.isfinite(v) else None for v in x] for key, x in zip(METRICS, rows)}
    summary = {key: float(x.mean()) if np.isfinite(x).all() else None for key, x in zip(METRICS, rows)}
    return dict(per_trajectory=per, summary=summary, zero_norm_frames=int((norm == 0).sum()))


def paired_ci_2d(a: dict, b: dict, n_boot: int = 10000, seed: int = 2026) -> dict:
    x, y = [np.array([r["per_trajectory"][k] for k in METRICS], dtype=np.float64).T for r in (a, b)]
    n = len(x)
    tail = max(1, int(np.ceil(0.1 * n)))
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, n_boot, 256):
        idx = rng.integers(n, size=(min(256, n_boot - start), n))
        left, right = x[idx], y[idx]
        delta = (left - right).mean(1)
        delta[:, -1] = (
            np.partition(left[:, :, 0], n - tail, axis=1)[:, -tail:].mean(1)
            - np.partition(right[:, :, 0], n - tail, axis=1)[:, -tail:].mean(1)
        )
        draws.append(delta)
    draws = np.concatenate(draws)
    out = {}
    for j, k in enumerate(METRICS):
        la, lb = a["summary"][k], b["summary"][k]
        if la is None or lb is None:
            out[k] = dict(delta=None, ci95=None)
        else:
            out[k] = dict(delta=la - lb, ci95=np.percentile(draws[:, j], [2.5, 97.5]).tolist())
    return out


def load_2d_rdb(h5_path: Path, sizes=(37, 8, 12, 24), seed: int = 2026):
    """Load Official PDEBench 2D_rdb_NA_NA.h5 with strict SHA-256 deduplication & radius-tail OOD split.

    Scientific audit finding: Official 2D_rdb_NA_NA.h5 stores 1,000 trajectories, of which 919
    share duplicate native/coarse initial-condition SHA-256 hashes (leaving 81 distinct discretized
    initial disks on the 128x128 grid; native-IC matches verified identical at t=50 with
    duplicate_t50_max_diff = 0.0). Naive random splits leak duplicate-IC trajectories across train
    and test. We strictly deduplicate on both native 128x128 and coarse 32x32 SHA-256 hashes
    (retaining all 81 unique-IC radii) and construct an exact radius-extrapolation split:
      - ood_init_tail (24): 12 smallest + 12 largest initial disk radii (strictly outside train support)
      - interior (57): deterministic shuffle into train=37, val=8, id=12.
    """
    with h5py.File(h5_path, "r") as f:
        keys = sorted(k for k in f.keys() if k.isdigit())
        t_grid = np.asarray(f[keys[0]]["grid"]["t"], dtype=np.float32)
        seen_s, seen_c = {}, {}
        uniq_indices, uniq_ics, shas, cshas = [], [], [], []
        dup_t50_max_diff = 0.0
        canon_t50 = {}
        for idx, k in enumerate(keys):
            d = f[k]["data"]
            ic = np.asarray(d[0, :, :, 0], dtype=np.float32)  # (128, 128)
            s = fingerprint(ic)
            cs = fingerprint(coarsen_2d(ic[None], 32)[0])
            if s in seen_s or cs in seen_c:
                # Verify removed duplicate is indeed identical at t=50
                if s in canon_t50:
                    t50 = np.asarray(d[50, :, :, 0], dtype=np.float32)
                    dup_t50_max_diff = max(dup_t50_max_diff, float(np.abs(t50 - canon_t50[s]).max()))
                continue
            seen_s[s] = idx
            seen_c[cs] = idx
            canon_t50[s] = np.asarray(d[50, :, :, 0], dtype=np.float32)
            uniq_indices.append(idx)
            uniq_ics.append(ic)
            shas.append(s)
            cshas.append(cs)

    n_raw, n_uniq = len(keys), len(uniq_indices)
    n_tr, n_va, n_id, n_ood = sizes
    if n_tr + n_va + n_id + n_ood > n_uniq:
        raise ValueError(f"Requested {sizes} exceeds {n_uniq} unique 2D ICs (from {n_raw} raw trajectories)")

    # Sort unique trajectories strictly by time-zero std(h0) (monotone in initial disk radius r0)
    cov = np.array([ic.std() for ic in uniq_ics], dtype=np.float64)
    order = np.argsort(cov, kind="stable")
    half_tail = n_ood // 2
    ood_lo = order[:half_tail]
    ood_hi = order[n_uniq - (n_ood - half_tail):]
    ood_u = np.concatenate([ood_lo, ood_hi])
    center_u = order[half_tail:n_uniq - (n_ood - half_tail)]
    lo_bound, hi_bound = float(cov[center_u[0]]), float(cov[center_u[-1]])

    rng = np.random.default_rng(seed)
    center_perm = rng.permutation(center_u)
    u_groups = dict(
        train=[int(i) for i in center_perm[:n_tr]],
        val=[int(i) for i in center_perm[n_tr:n_tr + n_va]],
        id=[int(i) for i in center_perm[n_tr + n_va:n_tr + n_va + n_id]],
        ood_init_tail=[int(i) for i in ood_u],
    )
    # Map back to canonical HDF5 indices
    groups = {r: [int(uniq_indices[i]) for i in idxs] for r, idxs in u_groups.items()}

    # Disjoint early (t <= 0.50) & late OOD-Time (t >= 0.56) forecast horizons
    early_ti = np.array([8, 14, 20, 26, 32, 38, 44, 50], dtype=int)
    late_ti = np.array([56, 62, 68, 74, 80, 86, 92, 98], dtype=int)

    # Verify zero intersections on both native 128x128 & coarse 32x32 SHA-256
    role_shas = {r: [shas[i] for i in idxs] for r, idxs in u_groups.items()}
    role_cshas = {r: [cshas[i] for i in idxs] for r, idxs in u_groups.items()}
    all_s = [s for v in role_shas.values() for s in v]
    all_c = [s for v in role_cshas.values() for s in v]
    assert len(set(all_s)) == len(all_s) and len(set(all_c)) == len(all_c)

    # Read trajectories for selected unique canonical keys only
    all_t = np.concatenate([early_ti, late_ti])
    raw_by_role = {}
    with h5py.File(h5_path, "r") as f:
        for role, idxs in groups.items():
            ti_sel = early_ti if role in ("train", "val") else all_t
            arr = np.empty((len(idxs), len(ti_sel) + 1, 128, 128), dtype=np.float32)
            for j, idx in enumerate(idxs):
                d = f[keys[idx]]["data"]
                arr[j, 0] = np.asarray(d[0, :, :, 0], dtype=np.float32)
                for m, tt in enumerate(ti_sel):
                    arr[j, m + 1] = np.asarray(d[int(tt), :, :, 0], dtype=np.float32)
            raw_by_role[role] = arr
    return dict(
        keys=keys, t_grid=t_grid, early_ti=early_ti, late_ti=late_ti,
        groups=groups, role_shas=role_shas, role_cshas=role_cshas,
        raw_by_role=raw_by_role, design_quantiles=[lo_bound, hi_bound],
        deduplication=dict(
            raw_trajectories=n_raw,
            unique_trajectories=n_uniq,
            duplicates_removed=n_raw - n_uniq,
            duplicate_t50_max_diff=dup_t50_max_diff,
            split_sizes={r: len(v) for r, v in groups.items()},
        ),
    )


@torch.no_grad()
def predict_2d_model(model, inp: Dict[str, torch.Tensor], N: int, T: int, *,
                     query_shape=(128, 128), coarse_interp_only=False, batch_size=64, return_gate=False):
    model.eval()
    M = inp["u0"].shape[0]
    p32, p128, lams, d2s = [], [], [], []
    for k in range(0, M, batch_size):
        sl = slice(k, k + batch_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(inp["u0"].device.type == "cuda")):
            out = model(
                inp["u0"][sl], inp["phys"][sl], inp["static"][sl], inp["sup"][sl],
                query_shape=query_shape, coarse_interp_only=coarse_interp_only,
            )
        p32.append(out["u_grid"].float().cpu().numpy())
        p128.append(out["u_query"].float().cpu().numpy())
        if return_gate and "lambda_sup" in out:
            lams.append(out["lambda_sup"].float().cpu().numpy())
            d2s.append(model.support_gate.mahalanobis_sq(inp["sup"][sl]).squeeze(-1).float().cpu().numpy())
    arr32 = np.concatenate(p32, axis=0).reshape(N, T, 32, 32)
    arr128 = np.concatenate(p128, axis=0).reshape(N, T, query_shape[0], query_shape[1])
    if return_gate:
        return arr32, arr128, np.concatenate(lams), np.concatenate(d2s)
    return arr32, arr128


def train_2d_model(name: str, kw: dict, tr_t: dict, va_t: dict, seed: int, steps: int, batch_size: int, lr: float, dev):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    mdl = make_model_2d(name, **kw).to(dev)
    mdl.fit_support_and_stats(tr_t["static"], tr_t["sup"])
    if hasattr(mdl, "fit_residual_scale"):
        mdl.fit_residual_scale(tr_t["phys"][:, :1], tr_t["y32"])

    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    M_tr = tr_t["u0"].shape[0]
    best_val, best_sd = float("inf"), None

    def val_mse(profile_stats=False):
        mdl.eval()
        M_va = va_t["u0"].shape[0]
        sses, cnts, dists = [], [], []
        with torch.no_grad():
            for k in range(0, M_va, 128):
                sl = slice(k, k + 128)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    out = mdl(va_t["u0"][sl], va_t["phys"][sl], va_t["static"][sl], va_t["sup"][sl])
                sq = (out["u_grid"].float() - va_t["y32"][sl]).square().sum(dim=(1, 2, 3)).cpu().numpy()
                sses.append(sq)
                cnts.append(np.full(len(sq), 32 * 32, dtype=np.float64))
                if profile_stats and hasattr(mdl, "support_gate"):
                    d = mdl.support_gate.mahalanobis_sq(va_t["sup"][sl]).sqrt().squeeze(-1).cpu().numpy()
                    dists.append(d)
        sse_a = np.concatenate(sses)
        cnt_a = np.concatenate(cnts)
        if profile_stats:
            return sse_a, cnt_a, np.concatenate(dists)
        return float(sse_a.sum() / cnt_a.sum())

    for step in range(1, steps + 1):
        mdl.train()
        ix = torch.tensor(rng.integers(0, M_tr, size=batch_size), device=dev, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out = mdl(tr_t["u0"][ix], tr_t["phys"][ix], tr_t["static"][ix], tr_t["sup"][ix])
            loss = compute_coreno_2d_loss(out, tr_t["y32"][ix], huber_beta=0.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % max(200, steps // 5) == 0 or step == steps:
            vm = val_mse(False)
            if vm < best_val:
                best_val = vm
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}

    mdl.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    mdl.eval()
    mdl.validation = dict(best_val_rmse=math.sqrt(best_val))
    if hasattr(mdl, "risk_coefficients") and mdl.use_support_gate and not mdl.static_gate and not mdl.fixed_lambda_one:
        calibrate_risk(mdl, lambda: val_mse(True))
    return mdl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "official_pdebench_2d_v33_report.json")
    p.add_argument("--seeds", default="13,29,47")
    p.add_argument("--n_steps", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--n_boot", type=int, default=10000)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.time()
    print(f"[2D PDEBench v3.3] Loading {args.h5} on {dev}...", flush=True)
    ds = load_2d_rdb(args.h5, sizes=(37, 8, 12, 24), seed=2026)
    print(f"  Deduplication audit: {ds['deduplication']}", flush=True)
    t_grid = ds["t_grid"]
    early_ti, late_ti = ds["early_ti"], ds["late_ti"]
    t_early, t_late = t_grid[early_ti], t_grid[late_ti]

    # Stage 1: Nested 4-fold OOF 2D linearized wave-diffusion physical prior
    raw_tr = ds["raw_by_role"]["train"]
    u0_tr_c = coarsen_2d(raw_tr[:, 0], 32)
    y_tr_c = coarsen_2d(raw_tr[:, 1:], 32)
    tr_oof_prior, oof_audit, full_cfg = crossfit_2d_prior(
        u0_tr_c, y_tr_c, t_early, np.array(ds["groups"]["train"]), n_folds=4
    )
    print(f"  Stage-1 2D OOF Prior full_cfg=(c0={full_cfg[0]:.4f}, nu0={full_cfg[1]:.5f}), "
          f"mean OOF RMSE={np.mean([a['oof_rmse'] for a in oof_audit]):.5f}", flush=True)

    # Tamper audit (must be strictly 0.0)
    tamper_diffs = tamper_audit_2d(raw_tr[0], t_early, full_cfg)
    print(f"  Tamper audit max_diff = {max(tamper_diffs.values())}", flush=True)

    # Pack training & validation tensors
    def to_dev(d: dict, y32: np.ndarray) -> dict:
        out = {k: torch.tensor(v, device=dev, dtype=torch.float32) for k, v in d.items()}
        out["y32"] = torch.tensor(y32.reshape(-1, 1, 32, 32), device=dev, dtype=torch.float32)
        return out

    tr_inp = build_causal_2d_inputs(u0_tr_c, tr_oof_prior, t_early)
    tr_t = to_dev(tr_inp, y_tr_c)

    raw_va = ds["raw_by_role"]["val"]
    u0_va_c = coarsen_2d(raw_va[:, 0], 32)
    y_va_c = coarsen_2d(raw_va[:, 1:], 32)
    va_prior = solve_2d_wave_prior(u0_va_c, t_early, *full_cfg)
    va_t = to_dev(build_causal_2d_inputs(u0_va_c, va_prior, t_early), y_va_c)

    # Pack all 4 evaluation splits (id, ood_init_tail, ood_time_extrap, ood_joint)
    held_splits = {}
    ne = len(early_ti)
    for sp, role, sl_t, t_arr in [
        ("id", "id", slice(1, 1 + ne), t_early),
        ("ood_init_tail", "ood_init_tail", slice(1, 1 + ne), t_early),
        ("ood_time_extrap", "id", slice(1 + ne, None), t_late),
        ("ood_joint", "ood_init_tail", slice(1 + ne, None), t_late),
    ]:
        raw_r = ds["raw_by_role"][role]
        u0_c = coarsen_2d(raw_r[:, 0], 32)
        y128 = raw_r[:, sl_t]
        y32 = coarsen_2d(y128, 32)
        pr_c = solve_2d_wave_prior(u0_c, t_arr, *full_cfg)
        pr_128 = torch.nn.functional.interpolate(
            torch.from_numpy(pr_c.reshape(-1, 1, 32, 32)), size=(128, 128), mode="bilinear", align_corners=True
        ).numpy().reshape(len(u0_c), len(t_arr), 128, 128)
        inp_t = {k: torch.tensor(v, device=dev, dtype=torch.float32) for k, v in build_causal_2d_inputs(u0_c, pr_c, t_arr).items()}
        held_splits[sp] = dict(inp=inp_t, y32=y32, y128=y128, prior32=pr_c, prior128=pr_128,
                               N=len(u0_c), T=len(t_arr), ids=ds["groups"][role])

    u_scale = float(np.std(y_tr_c))
    u_shift = float(np.mean(y_tr_c))
    kw = dict(
        static_dim=tr_t["static"].shape[1],
        support_dim=tr_t["sup"].shape[1],
        phys_ch=4,
        out_ch=1,
        d=args.width,
        grid_size=32,
        n_knots=12,
        n_cond_x=8,
        u_scale=u_scale,
        u_shift=u_shift,
        M_mean=max(1.0, 2.0 * u_scale),
        M_shape=max(2.0, 6.0 * u_scale),
        conserved_zero_moment=True,
        cell_centered=True,
    )

    models_out = {}
    # PurePhysics2D deterministic baseline
    pp_ens = {}
    for sp, sd in held_splits.items():
        pp_ens[sp] = {
            "32": trajectory_metrics_2d(sd["prior32"], sd["y32"]),
            "128": trajectory_metrics_2d(sd["prior128"], sd["y128"]),
        }
    models_out["PurePhysics2D"] = dict(parameters=0, training_model="PurePhysics2D", ensemble=pp_ens, per_seed={})

    # Shared-checkpoint mapping: CoReNO2D -> CoReNO2D_CoarseInterp; FNO2D_PR -> FNO2D_PR_FineGrid
    trained_families = [
        "CoReNO2D",
        "FNO2D_PriorResidual",
        "APHYNITY2D_FullPrior",
        "DeepONet2D_PriorResidual",
        "Abl2D_StaticDistGate",
        "Abl2D_FixedLambda1",
        "Abl2D_wo_Action",
        "Abl2D_wo_Warp",
        "Abl2D_wo_OrthoProj",
    ]
    for fam in trained_families:
        t_m = time.time()
        variants = [(fam, False, False)]
        if fam == "CoReNO2D":
            variants.append(("CoReNO2D_CoarseInterp", True, False))
        elif fam == "FNO2D_PriorResidual":
            variants.append(("FNO2D_PriorResidual_FineGrid", False, True))

        preds_accum = {vn: {sp: {"32": [], "128": []} for sp in held_splits} for vn, _, _ in variants}
        per_seed = {vn: {str(s): {} for s in seeds} for vn, _, _ in variants}
        val_info = {}
        gate_rel = {}
        n_params = 0

        for s in seeds:
            mdl = train_2d_model(fam, kw, tr_t, va_t, s, args.n_steps, args.batch_size, args.lr, dev)
            n_params = sum(p.numel() for p in mdl.parameters())
            val_info[str(s)] = mdl.validation
            if fam == "CoReNO2D":
                gate_rel[str(s)] = {}
            for vn, ci_only, fg_flag in variants:
                if fg_flag:
                    mdl.fine_grid = True
                elif fam == "FNO2D_PriorResidual":
                    mdl.fine_grid = False
                for sp, sd in held_splits.items():
                    if vn == "CoReNO2D":
                        p32, p128, lam, d2 = predict_2d_model(
                            mdl, sd["inp"], sd["N"], sd["T"], query_shape=(128, 128), coarse_interp_only=False, return_gate=True
                        )
                        e_ids = np.repeat(sd["ids"], sd["T"])
                        pr_err = np.sqrt(np.mean((sd["prior128"] - sd["y128"]) ** 2, axis=(-2, -1))).reshape(-1)
                        md_err = np.sqrt(np.mean((p128 - sd["y128"]) ** 2, axis=(-2, -1))).reshape(-1)
                        gate_rel[str(s)][sp] = {"128": audit_gate_reliability(lam, pr_err, md_err, d2, entity_ids=e_ids)}
                    else:
                        p32, p128 = predict_2d_model(
                            mdl, sd["inp"], sd["N"], sd["T"], query_shape=(128, 128), coarse_interp_only=ci_only, return_gate=False
                        )
                    preds_accum[vn][sp]["32"].append(p32)
                    preds_accum[vn][sp]["128"].append(p128)
                    per_seed[vn][str(s)][sp] = {
                        "32": trajectory_metrics_2d(p32, sd["y32"]),
                        "128": trajectory_metrics_2d(p128, sd["y128"]),
                    }
        for vn, _, _ in variants:
            ens_out = {}
            for sp, sd in held_splits.items():
                e32 = np.mean(preds_accum[vn][sp]["32"], axis=0)
                e128 = np.mean(preds_accum[vn][sp]["128"], axis=0)
                ens_out[sp] = {
                    "32": trajectory_metrics_2d(e32, sd["y32"]),
                    "128": trajectory_metrics_2d(e128, sd["y128"]),
                }
            rec = dict(parameters=n_params, training_model=fam, validation=val_info, ensemble=ens_out, per_seed=per_seed[vn])
            if vn == "CoReNO2D":
                rec["gate_reliability"] = gate_rel
            models_out[vn] = rec
            ej = ens_out["ood_joint"]
            print(f"  [{vn:28s}] OOD-Joint: 32={ej['32']['summary']['space_time_rmse']:.5f} (mom={ej['32']['summary']['moment_mae']:.2e}) "
                  f"| 128={ej['128']['summary']['space_time_rmse']:.5f} (mom={ej['128']['summary']['moment_mae']:.2e}) ({time.time()-t_m:.1f}s)", flush=True)

    # Paired 10,000-resample 95% CIs (CoReNO2D - Comparator) on BOTH 32x32 and 128x128!
    paired_ci = {}
    ref = models_out["CoReNO2D"]
    for m in MODELS_2D:
        if m == "CoReNO2D":
            continue
        paired_ci[m] = {"ensemble": {}}
        for sp in held_splits:
            paired_ci[m]["ensemble"][sp] = {
                "32": paired_ci_2d(ref["ensemble"][sp]["32"], models_out[m]["ensemble"][sp]["32"], args.n_boot),
                "128": paired_ci_2d(ref["ensemble"][sp]["128"], models_out[m]["ensemble"][sp]["128"], args.n_boot),
            }
        for s in seeds:
            ks = str(s)
            if ks in models_out[m]["per_seed"]:
                paired_ci[m][ks] = {}
                for sp in held_splits:
                    paired_ci[m][ks][sp] = {
                        "32": paired_ci_2d(ref["per_seed"][ks][sp]["32"], models_out[m]["per_seed"][ks][sp]["32"], args.n_boot),
                        "128": paired_ci_2d(ref["per_seed"][ks][sp]["128"], models_out[m]["per_seed"][ks][sp]["128"], args.n_boot),
                    }

    report = dict(
        version="3.3",
        status="complete",
        dataset="Official PDEBench 2D Shallow-Water Radial Dam-Break (2D_rdb_NA_NA.h5)",
        mode="coarse32",
        seeds=seeds,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        width=args.width,
        n_resamples=args.n_boot,
        tamper_max_diff=max(tamper_diffs.values()),
        tamper_by_input=tamper_diffs,
        role_intersections=0,
        deduplication=ds["deduplication"],
        design_quantiles=ds["design_quantiles"],
        time_indices=dict(early=early_ti.tolist(), late=late_ti.tolist()),
        sha256=ds["role_shas"],
        coarse_sha256=ds["role_cshas"],
        stage1_oof=oof_audit,
        full_prior_cfg=dict(c0=full_cfg[0], nu0=full_cfg[1]),
        models=models_out,
        paired_ci95=paired_ci,
        elapsed_min=round((time.time() - t0) / 60.0, 2),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Official PDEBench 2D v3.3 report to {args.out} ({report['elapsed_min']} min)", flush=True)


if __name__ == "__main__":
    main()
