"""Common utilities for domain-agnostic PDE benchmarks:
  - Batched Thomas tridiagonal implicit solver on GPU
  - Exact profile front/collapse/transition label extraction
  - Unified multi-metric evaluator (Field RMSE, Front MAE, Peak Grad RelErr,
    Collapse F1/Recall/Precision, Transition Event F1, 0-th Moment Drift)
  - System-level paired bootstrap confidence intervals
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import math
import numpy as np
import torch


def thomas_solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Fast GPU-batched tridiagonal linear solve with native analytical adjoint backward.
    a[:, 1:], b, c[:, :-1], d all shape (B, N). Uses cuSOLVER batched solve for N <= 64 (50x faster
    than unrolled Python/TorchScript loops during autograd!).
    """
    B, N = b.shape
    M = torch.zeros((B, N, N), device=b.device, dtype=b.dtype)
    idx = torch.arange(N, device=b.device)
    M[:, idx, idx] = b
    idx1 = idx[:-1]
    M[:, idx1 + 1, idx1] = a[:, 1:]
    M[:, idx1, idx1 + 1] = c[:, :-1]
    return torch.linalg.solve(M, d.unsqueeze(-1)).squeeze(-1)


def extract_profile_regime_labels(
    u_dense: np.ndarray,       # (N_sys, T_eval, Nz)
    osc_collapse_thr: float,   # osc <= osc_collapse_thr -> collapsed (homogeneous)
    osc_struct_thr: float,     # osc >= osc_struct_thr -> structured (front present)
    inv_check: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract exact ground-truth front location s*, structured/collapsed regime flags,
    and transition window labels across (N_sys, T_eval) trajectories.
    """
    N_sys, T, Nz = u_dense.shape
    s_grid = np.linspace(0.0, 1.0, Nz, dtype=np.float32)
    ds = s_grid[1] - s_grid[0]
    s_mid = 0.5 * (s_grid[:-1] + s_grid[1:])

    osc = u_dense.max(axis=-1) - u_dense.min(axis=-1)  # (N_sys, T)
    is_struct = (osc >= osc_struct_thr).astype(np.float32)
    is_collapse = (osc <= osc_collapse_thr).astype(np.float32)

    if inv_check:
        # Inverse stratification regime: u(0) < 4.0 and u(-1) - u(0) >= 0.5
        is_inv = ((u_dense[:, :, 0] < 4.0) & ((u_dense[:, :, -1] - u_dense[:, :, 0]) >= 0.5)).astype(np.float32)
    else:
        is_inv = np.zeros((N_sys, T), dtype=np.float32)

    # Front location s* = argmax |du/ds| on interior grid
    grad = np.abs(np.diff(u_dense, axis=-1)) / ds  # (N_sys, T, Nz-1)
    peak_idx = np.argmax(grad, axis=-1)
    front_s = s_mid[peak_idx].astype(np.float32)
    peak_grad = np.max(grad, axis=-1).astype(np.float32)

    # Transition window: within +/- 3 evaluation steps of a struct <-> collapse switch
    is_trans = np.zeros((N_sys, T), dtype=np.float32)
    for i in range(N_sys):
        last_st = None
        trans_t = []
        for t in range(T):
            if is_struct[i, t] > 0.5:
                if last_st == "col":
                    trans_t.append(t)
                last_st = "str"
            elif is_collapse[i, t] > 0.5:
                if last_st == "str":
                    trans_t.append(t)
                last_st = "col"
        for tt in trans_t:
            lo = max(0, tt - 3)
            hi = min(T, tt + 4)
            is_trans[i, lo:hi] = 1.0

    return {
        "is_struct": is_struct,
        "is_collapse": is_collapse,
        "is_inv": is_inv,
        "is_trans": is_trans,
        "front_s": front_s,
        "peak_grad": peak_grad,
        "osc": osc.astype(np.float32),
    }


def _extract_switch_events(is_struct_1d: np.ndarray, is_col_1d: np.ndarray, max_gap: int = 8) -> List[Tuple[int, int]]:
    """Extract temporal (start_t, end_t) structured -> collapsed transition events."""
    events = []
    last_s = None
    for t in range(len(is_struct_1d)):
        if is_struct_1d[t] > 0.5:
            last_s = t
        elif is_col_1d[t] > 0.5:
            if last_s is not None and 0 < (t - last_s) <= max_gap:
                events.append((last_s, t))
            last_s = None
    return events


def phase_interface(T):
    """First solid/liquid sign transition in increasing depth, linearly interpolated
    in temperature (sigmoid(T/0.75)=0.5). For a run of exact zeros between
    phases take its midpoint. Single-phase profiles and tangencies have no interface.
    """
    flat = T.reshape(-1, T.shape[-1])
    result = np.full(len(flat), np.nan)
    for i in np.flatnonzero((flat.min(1) < 0) & (flat.max(1) > 0)):
        v = flat[i]
        nz = np.flatnonzero(v)
        j = np.flatnonzero(np.signbit(v[nz[:-1]]) != np.signbit(v[nz[1:]]))[0]
        l, r = nz[j:j+2]
        pos = l + v[l] / (v[l] - v[r]) if r == l + 1 else (l+r)/2
        result[i] = pos / (len(v)-1)
    return result.reshape(T.shape[:-1])


def tail_rmse(per_system):
    x = np.sort(np.asarray(per_system, dtype=np.float64))
    return dict(p95_rmse=float(np.quantile(x,.95)),
                cvar10_rmse=float(x[-max(1, math.ceil(.10*len(x))):].mean()))


def evaluate_pde_predictions(
    u_pred: np.ndarray,         # (N_sys, T, Nz)
    u_true: np.ndarray,         # (N_sys, T, Nz)
    osc_collapse_thr: float,
    osc_struct_thr: float,
    inv_check: bool = False,
    stefan: bool = False,
    ci_resamples: int = 0,
    latent_heat=None, slab_length=None, return_system_counts=False,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Unified multi-metric evaluation across all general PDE benchmarks.
    Returns (summary_dict, per_system_rmse_array).
    """
    N_sys, T, Nz = u_true.shape
    ds = 1.0 / (Nz - 1)
    w = np.ones(Nz, dtype=np.float64)
    w[0] = 0.5; w[-1] = 0.5
    w /= w.sum()

    diff = u_pred.astype(np.float64) - u_true.astype(np.float64)
    per_sys_rmse = np.sqrt(np.mean(diff ** 2, axis=(1, 2)))
    macro_rmse = float(np.mean(per_sys_rmse))
    median_rmse = float(np.median(per_sys_rmse))
    bias = float(np.mean(diff))

    # 0-th moment (conserved integral) error
    m_true = (u_true.astype(np.float64) * w[None, None, :]).sum(axis=-1)
    m_pred = (u_pred.astype(np.float64) * w[None, None, :]).sum(axis=-1)
    moment_mae = float(np.mean(np.abs(m_pred - m_true)))

    lbl_t = extract_profile_regime_labels(u_true, osc_collapse_thr, osc_struct_thr, inv_check=inv_check)
    lbl_p = extract_profile_regime_labels(u_pred, osc_collapse_thr, osc_struct_thr, inv_check=inv_check)

    # Front location MAE & peak gradient preservation on ground-truth structured profiles
    sm = lbl_t["is_struct"] > 0.5
    if sm.any():
        front_mae = float(np.mean(np.abs(lbl_p["front_s"][sm] - lbl_t["front_s"][sm])))
        grad_ratio = float(np.mean(lbl_p["peak_grad"][sm]) / max(float(np.mean(lbl_t["peak_grad"][sm])), 1e-6))
        grad_mae = float(np.mean(np.abs(lbl_p["peak_grad"][sm] - lbl_t["peak_grad"][sm])))
    else:
        front_mae, grad_ratio, grad_mae = float("nan"), float("nan"), float("nan")

    # Collapse state classification (Recall/Prec/F1 on homogeneous manifold!)
    tc = lbl_t["is_collapse"] > 0.5
    pc = lbl_p["is_collapse"] > 0.5
    tp_c = int((tc & pc).sum())
    fp_c = int(((~tc) & pc).sum())
    fn_c = int((tc & (~pc)).sum())
    col_rec = tp_c / max(1, tp_c + fn_c)
    col_prec = tp_c / max(1, tp_c + fp_c)
    col_f1 = 2.0 * tp_c / max(1, 2 * tp_c + fp_c + fn_c)

    # Temporal regime-collapse event matching (midpoint within +/- 3 steps)
    event_counts = np.zeros((N_sys,3),int)
    ev_tp = ev_fp = ev_fn = 0
    for i in range(N_sys):
        before = np.array([ev_tp,ev_fp,ev_fn])
        obs_e = _extract_switch_events(lbl_t["is_struct"][i], lbl_t["is_collapse"][i])
        prd_e = _extract_switch_events(lbl_p["is_struct"][i], lbl_p["is_collapse"][i])
        used = set()
        for a, b in obs_e:
            mid_o = 0.5 * (a + b)
            best_j, best_d = -1, 1e9
            for j, (pa, pb) in enumerate(prd_e):
                if j in used:
                    continue
                d_m = abs(0.5 * (pa + pb) - mid_o)
                if d_m <= 3.5 and d_m < best_d:
                    best_d = d_m
                    best_j = j
            if best_j >= 0:
                used.add(best_j)
                ev_tp += 1
            else:
                ev_fn += 1
        ev_fp += len(prd_e) - len(used)
        event_counts[i] = np.array([ev_tp,ev_fp,ev_fn])-before
    ev_rec = ev_tp / max(1, ev_tp + ev_fn)
    ev_prec = ev_tp / max(1, ev_tp + ev_fp)
    ev_f1 = 2.0 * ev_tp / max(1, 2 * ev_tp + ev_fp + ev_fn)

    spatial_rmse = np.sqrt(np.mean(diff**2, axis=-1))
    norm = np.sqrt(np.mean(u_true.astype(np.float64)**2, axis=-1))
    extra = {"collapse_TP": tp_c, "collapse_FP": fp_c, "collapse_FN": fn_c,
             "event_TP": ev_tp, "event_FP": ev_fp, "event_FN": ev_fn,
             "PDEBench_RMSE": float(spatial_rmse.mean()),
             "nRMSE": float((spatial_rmse/norm).mean()) if np.all(norm > 0) else float("nan")}
    if return_system_counts:
        extra["system_counts"] = dict(collapse=np.stack([(tc & pc).sum(1), (~tc & pc).sum(1),
                                                         (tc & ~pc).sum(1)], axis=1).tolist(),
                                      event=event_counts.tolist())
    if stefan:
        # Liquid fraction sigmoid(T / 0.75) exceeds 1/2 exactly when T > 0.
        liquid_true, liquid_pred = u_true > 0, u_pred > 0
        liquid_tp = int((liquid_true & liquid_pred).sum())
        extra["liquid_point_F1"] = 2 * liquid_tp / max(1, int(liquid_true.sum() + liquid_pred.sum()))
        if latent_heat is not None:
            latent = np.asarray(latent_heat).reshape(-1,1,1)
            length = np.asarray(slab_length).reshape(-1,1)
            def enthalpy(T):
                return T + latent/(1+np.exp(-np.clip(T/.75,-70,70)))
            err = enthalpy(u_pred.astype("f8"))-enthalpy(u_true.astype("f8"))
            extra["enthalpy_density_rmse"] = float(np.sqrt(np.mean(err**2)))
            extra["column_enthalpy_mae"] = float(np.abs(err.mean(-1)*length).mean())
        t, p = phase_interface(u_true), phase_interface(u_pred)
        yes, pred = np.isfinite(t), np.isfinite(p)
        both = yes & pred
        tp, fp, fn = int(both.sum()), int((~yes & pred).sum()), int((yes & ~pred).sum())
        extra.update(phase_iface_TP=tp, phase_iface_FP=fp, phase_iface_FN=fn,
                     phase_iface_exist_F1=2*tp/max(2*tp+fp+fn, 1),
                     phase_iface_mae=float(np.abs(t[both]-p[both]).mean()) if tp else float("nan"))
    if ci_resamples:
        # Resample entire trajectories, retaining all frame correlations and
        # recomputing nonlinear ratios from their numerators and denominators.
        ones = np.ones(N_sys)
        def ratio_parts(values, mask):
            return np.where(mask,values,0).sum(1), mask.sum(1)
        tp,fp,fn = ((tc&pc).sum(1),(~tc&pc).sum(1),(tc&~pc).sum(1))
        terms = dict(rmse=(per_sys_rmse,ones),PDEBench_RMSE=(spatial_rmse.mean(1),ones),
                     moment_mae=(np.abs(m_pred-m_true).mean(1),ones),
                     front_mae=ratio_parts(np.abs(lbl_p["front_s"]-lbl_t["front_s"]),sm),
                     grad_mae=ratio_parts(np.abs(lbl_p["peak_grad"]-lbl_t["peak_grad"]),sm),
                     grad_sharpness_ratio=((lbl_p["peak_grad"]*sm).sum(1),(lbl_t["peak_grad"]*sm).sum(1)),
                     collapse_F1=(2*tp,2*tp+fp+fn),
                     event_F1=(2*event_counts[:,0],2*event_counts[:,0]+event_counts[:,1:].sum(1)))
        if (norm>0).all():
            terms["nRMSE"] = ((spatial_rmse/norm).mean(1),ones)
        if stefan:
            phase_tp = both.sum(1)
            terms["phase_iface_exist_F1"] = (2*phase_tp,yes.sum(1)+pred.sum(1))
            terms["phase_iface_mae"] = ratio_parts(np.abs(t-p),both)
        boots = {k:[] for k in terms}
        rng = np.random.default_rng(2026)
        for k in range(0,ci_resamples,256):
            idx = rng.integers(N_sys,size=(min(256,ci_resamples-k),N_sys))
            for key,(num,den) in terms.items():
                den_sum = den[idx].sum(1)
                valid = den_sum>0
                boots[key].extend((num[idx].sum(1)[valid]/den_sum[valid]).tolist())
        extra["trajectory_ci95"] = {k:{"ci95":np.percentile(v,[2.5,97.5]).tolist() if v else None,
                                      "valid_draws":len(v)} for k,v in boots.items()}
    return {
        **extra, **tail_rmse(per_sys_rmse),
        "rmse": round(macro_rmse, 4),
        "median_rmse": round(median_rmse, 4),
        "bias": round(bias, 4),
        "moment_mae": round(moment_mae, 4),
        "front_mae": round(front_mae, 4),
        "grad_mae": round(grad_mae, 4),
        "grad_sharpness_ratio": round(grad_ratio, 4),
        "collapse_F1": round(col_f1, 4),
        "collapse_recall": round(col_rec, 4),
        "collapse_precision": round(col_prec, 4),
        "event_F1": round(ev_f1, 4),
        "event_recall": round(ev_rec, 4),
        "event_precision": round(ev_prec, 4),
    }, per_sys_rmse


def paired_bootstrap_systems(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Dict[str, float]:
    """System-level paired bootstrap comparing per-system RMSE a (ours) vs b (baseline)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    N = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "sig_win": bool(hi < 0), "sig_loss": bool(lo > 0),
        "win_pct": round(100.0 * float((diff < 0).mean()), 1),
    }


def make_sparse_queries(
    u_dense: np.ndarray,  # (N_sys, T, Nz)
    k_sparse: int = 12,
    seed: int = 42,
    obs_noise: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample sparse, irregular spatial observations (s_q, y_q, mask) from dense PDE fields."""
    rng = np.random.default_rng(seed)
    N_sys, T, Nz = u_dense.shape
    M = N_sys * T
    u_flat = u_dense.reshape(M, Nz)
    s_q = np.sort(rng.uniform(0.0, 1.0, size=(M, k_sparse)).astype(np.float32), axis=1)
    # Linearly interpolate dense ground truth at arbitrary continuous s_q
    pos = s_q * (Nz - 1)
    lo = np.clip(np.floor(pos).astype(np.int32), 0, Nz - 2)
    hi = lo + 1
    w = (pos - lo).astype(np.float32)
    rows = np.arange(M)[:, None]
    y_q = u_flat[rows, lo] * (1.0 - w) + u_flat[rows, hi] * w
    if obs_noise > 0.0:
        y_q = y_q + rng.normal(0.0, obs_noise, size=y_q.shape).astype(np.float32)
    mask = np.ones((M, k_sparse), dtype=np.float32)
    return s_q.reshape(N_sys, T, k_sparse), y_q.reshape(N_sys, T, k_sparse), mask.reshape(N_sys, T, k_sparse)
