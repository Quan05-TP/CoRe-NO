"""Fresh Unexposed-IC 1D Attribution Suite on Official PDEBench HDF5 Trajectories (CoRe-NO v5.0).

Supports THREE official 1D PDEBench PDE families:
  1. `burgers`:   1D_Burgers_Sols_Nu{0.1, 0.01, 0.001}.hdf5 (closed periodic conservation, OOD viscosity)
                  Strictly excludes ALL archived v3 (3,840), v3.2/v3.3 (1,840), AND v4.0 (1,840) ICs ->
                  draws 1,840 brand-new 100% never-before-exposed ICs (`v3_int==v33_int==v40_int==0`).
  2. `advection`: 1D_Advection_Sols_beta0.4.hdf5 (10,000 rich non-constant periodic transport waves,
                  closed periodic conservation, SHA-256 deduplicated, OOD-Init-TV-Tail + OOD-Time + OOD-Joint!).
  3. `diffsorp`:  1D_diff-sorp_NA_NA.h5 (open moving-front reaction-diffusion, strictly excludes v3, v3.3, v4.0).

Includes:
  - Equal-constraint external comparators (`FNO_PriorResidual_MeanProj`, `Transolver_PriorResidual_MeanProj`)
  - Registration-specific external comparator (`DiffeoFNO_PriorResidual`, DIMON/DNO style)
  - All 6 cleanly isolated single-switch ablations (`Abl_GlobalScalarGate`, `Abl_StateMeanProj`,
    `Abl_FixedLambda1`, `Abl_StaticDistGate`, `Abl_wo_Warp`, `Abl_wo_CosAlign`)
  - Localized Quiet-Zone vs Shock-Zone RMSE diagnostics + full compute/latency profiling!
"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.common_bench import extract_profile_regime_labels
from core_no.train_v5 import train_one_model_1d_v5, benchmark_inference_latency
from pdebench_official.run_pdebench_icml import (
    _extract_phys_features,
    crossfit,
    project_field,
    thresholds,
)
from pdebench_official.run_pdebench_attribution_v32 import (
    ARCHIVE,
    IC,
    METRICS,
    archive_hashes,
    catalogue,
    fingerprint,
    pack_inputs,
    paired_ci,
    read_labels,
    select_splits,
    time_indices,
    trajectory_metrics,
)
from pdebench_official.run_pdebench_attribution_v40 import ARCHIVE_V33, v33_hashes
from run_local_icml_benchmarks import _to_flat_tensors, device, source_digests, digest
from run_local_v32_confirmatory import INPUTS, field_audit, predict

ARCHIVE_V40 = ROOT / "results" / "official_pdebench_attribution_v40_report.json"

MODELS_V50_CLOSED = (
    "PurePhysics",
    "CoReNO",
    "CoReNO_CoarseInterp",
    "DiffeoFNO_PriorResidual",
    "FNO_PriorResidual_MeanProj",
    "Transolver_PriorResidual_MeanProj",
    "FNO_PriorResidual",
    "FNO_PriorResidual_FineGrid",
    "Transolver_PriorResidual",
    "Localized_FNO_PriorResidual",
    "APHYNITY_FullPrior",
    "DeepONet_PriorResidual",
    "Abl_GlobalScalarGate",
    "Abl_StateMeanProj",
    "Abl_FixedLambda1",
    "Abl_StaticDistGate",
    "Abl_wo_Warp",
    "Abl_wo_CosAlign",
)

MODELS_V50_OPEN = tuple(m for m in MODELS_V50_CLOSED if not m.endswith("_MeanProj"))


def save_v50_report(path: Path, report: dict):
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


def zone_localized_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Compute Quiet-Zone (bottom-50% |du/ds|) vs Active-Shock-Zone (top-20% |du/ds|) RMSE.
    Directly tests whether global state-level MeanProj leaks localized shock bias into quiet regions!
    """
    err2 = (pred.astype(np.float64) - truth.astype(np.float64)) ** 2  # (N, T, Z)
    grad = np.abs(np.gradient(truth.astype(np.float64), axis=-1))
    q50 = np.quantile(grad, 0.50, axis=-1, keepdims=True)
    q80 = np.quantile(grad, 0.80, axis=-1, keepdims=True)
    quiet_m = grad <= q50
    shock_m = grad >= q80
    quiet_rmse = float(np.sqrt(err2[quiet_m].mean())) if quiet_m.any() else 0.0
    shock_rmse = float(np.sqrt(err2[shock_m].mean())) if shock_m.any() else 0.0
    return dict(quiet_zone_rmse=quiet_rmse, shock_zone_rmse=shock_rmse)


def _solve_advection_prior(u0_batch: np.ndarray, t_grid: np.ndarray, c_eff: float, nu_eff: float) -> np.ndarray:
    """Exact spectral solver for misspecified 1D periodic linear advection-diffusion prior:
         du/dt + c_eff * du/dx = nu_eff * d2u/dx2   on periodic [0, 1].
    Preserves EXACT 0-th moment conservation <p(t), dx> == <u0, dx> identically for all t!
    """
    N, m = u0_batch.shape
    u0_hat = np.fft.rfft(u0_batch.astype(np.float64), axis=-1)
    k = 2.0 * np.pi * np.fft.rfftfreq(m, d=1.0 / m)
    t_b = (t_grid - t_grid[0]).astype(np.float64)[None, :, None]
    mult = np.exp((-float(nu_eff) * (k[None, None, :] ** 2) - 1j * float(c_eff) * k[None, None, :]) * t_b)
    mult[:, :, 0] = 1.0
    u_m = np.fft.irfft(u0_hat[:, None, :] * mult, n=m, axis=-1).astype(np.float32)
    return np.concatenate([u_m, u_m[..., :1]], axis=-1)


def _crossfit_advection(tr_ic: np.ndarray, tr_c: np.ndarray, t: np.ndarray, ti: np.ndarray, ids: np.ndarray, folds: int = 4):
    """Strict 4-fold inner OOF cross-fitting of misspecified advection prior on training ICs only.
    Deliberately constrains prior speed to a misspecified grid (0.20..0.34 & 0.46..0.60, excluding exact
    beta=0.40) + numerical viscosity so the coarse physics prior carries realistic phase-velocity &
    dispersion mismatch that neural operators must correct!
    """
    # Misspecified physical prior grid (realistic ~15-25% wave-speed + numerical diffusion error)
    candidates = [
        (c, nu)
        for c in (0.24, 0.28, 0.32, 0.48, 0.52, 0.56)
        for nu in (1e-4, 3e-4, 1e-3, 3e-3)
    ]
    u0_m = tr_ic[:, :-1]
    scores = np.empty((len(tr_ic), len(candidates)), dtype=np.float64)
    for j, (c_eff, nu_eff) in enumerate(candidates):
        for lo in range(0, len(tr_ic), 64):
            sl = slice(lo, lo + 64)
            p = _solve_advection_prior(u0_m[sl], t[: int(ti.max()) + 1], c_eff, nu_eff)
            scores[sl, j] = np.mean((p[:, ti] - tr_c[sl][:, ti]) ** 2, axis=(1, 2))
    order = np.argsort(tr_ic.std(axis=-1))
    fids = np.empty(len(tr_ic), dtype=int)
    for k in range(folds):
        fids[order[k::folds]] = k
    configs, manifest = [], []
    for k in range(folds):
        fits, held = (fids != k), (fids == k)
        assert not (set(ids[fits]) & set(ids[held]))
        best = list(candidates[int(scores[fits].mean(0).argmin())])
        configs.append(best)
        manifest.append(dict(fold=k, n_fit=int(fits.sum()), n_held=int(held.sum()), config=best))
    full = list(candidates[int(scores.mean(0).argmin())])
    return fids, configs, full, manifest


def _pack_advection_inputs(native_ic: np.ndarray, t: np.ndarray, ti: np.ndarray, cfg, mode: str) -> Dict[str, np.ndarray]:
    """Strictly causal 1D Advection forward inputs from t=0 IC only."""
    ic64 = project_field(native_ic, 64, "burgers")
    p_seq = _solve_advection_prior(ic64[:, :-1], t[: int(ti.max()) + 1], cfg[0], cfg[1])
    pg, ph = _extract_phys_features(p_seq, 1.0)
    n, nt = len(native_ic), len(ti)
    t_norm = (t[ti] / max(float(t[-1]), 1e-6)).astype(np.float32)
    exog = np.stack([np.broadcast_to(t_norm[None, :], (n, nt)), np.full((n, nt), 0.4, dtype=np.float32)], axis=-1)
    u0_feat = ic64 if mode == "coarse64" else native_ic.astype(np.float32)
    ic_stats = np.stack([
        ic64[:, :-1].mean(axis=-1),
        ic64[:, :-1].std(axis=-1),
        ic64[:, :-1].max(axis=-1) - ic64[:, :-1].min(axis=-1),
        np.abs(np.diff(ic64, axis=-1)).sum(axis=-1),  # total variation at t=0
        np.sqrt(np.mean(ic64[:, :-1] ** 2, axis=-1)),
    ], axis=-1).astype(np.float32)
    static_base = np.concatenate([ic_stats, u0_feat], axis=-1)
    static = np.concatenate([
        np.broadcast_to(t_norm[None, :, None], (n, nt, 1)),
        np.broadcast_to(static_base[:, None, :], (n, nt, static_base.shape[-1])),
    ], axis=-1).astype(np.float32)
    sup = np.concatenate([
        np.broadcast_to(ic_stats[:, None, :], (n, nt, ic_stats.shape[-1])),
        np.broadcast_to(t_norm[None, :, None], (n, nt, 1)),
    ], axis=-1).astype(np.float32)
    return dict(
        u0=u0_feat,
        forcing_seq=np.broadcast_to(exog[:, :, None, :], (n, nt, 8, 2)).copy(),
        static_inv=static,
        support_vec=sup,
        phys_grid=pg[:, ti].copy(),
        phys_hyst=ph[:, ti].copy(),
    )


def extract_advection_bundle(data_dir: Path, out_dir: Path, sizes=(1200, 240, 200), split_seed=202605):
    """Extract SHA-256 deduplicated, rich non-constant 1D Advection (beta=0.4) bundle."""
    h5_path = data_dir / "1D_Advection_Sols_beta0.4.hdf5"
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "r") as f:
        tensor = f["tensor"]
        t = np.asarray(f["t-coordinate"], dtype=np.float32)[: tensor.shape[1]]
        n_tot = tensor.shape[0]
        ics = np.concatenate([np.asarray(tensor[i : i + 256, 0, :], dtype=np.float32) for i in range(0, n_tot, 256)])
    assert ics.shape[1] == 1024
    # Deduplicate on both native 1024 and coarse 64 SHA-256
    seen_s, seen_c = set(), set()
    uniq_idx, shas, cshas, tvs = [], [], [], []
    for i in range(n_tot):
        ic = ics[i]
        s = fingerprint(ic)
        cs = fingerprint(project_field(ic[None], 64, "burgers")[0])
        if s in seen_s or cs in seen_c:
            continue
        seen_s.add(s); seen_c.add(cs)
        uniq_idx.append(i); shas.append(s); cshas.append(cs)
        tvs.append(float(np.abs(np.diff(ic)).sum()))
    tvs = np.array(tvs, dtype=np.float64)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(uniq_idx))
    # Independent 10% design pool defines TV-tail OOD thresholds strictly at t=0
    design_n = max(100, len(perm) // 10)
    lo, hi = np.quantile(tvs[perm[:design_n]], [0.15, 0.85])
    rem = perm[design_n:]
    center = [int(i) for i in rem if lo <= tvs[i] <= hi]
    tail = [int(i) for i in rem if not (lo <= tvs[i] <= hi)]
    n_tr, n_va, n_te = sizes
    groups_u = dict(
        train=center[:n_tr],
        val=center[n_tr : n_tr + n_va],
        id=center[n_tr + n_va : n_tr + n_va + n_te],
        ood_init_tail=tail[:n_te],
    )
    # Disjoint early & late forecast horizons (t in [0.1..0.9] vs [1.0..1.9])
    early = np.arange(10, min(95, len(t)), 6, dtype=np.int64)
    late = np.arange(105, min(195, len(t)), 6, dtype=np.int64)
    groups = {k: [uniq_idx[i] for i in v] for k, v in groups_u.items()}
    groups["ood_time_extrap"] = groups["id"]
    groups["ood_joint"] = groups["ood_init_tail"]
    times = {k: (late if k in ("ood_time_extrap", "ood_joint") else early) for k in groups}
    role_shas = {k: [shas[i] for i in v] for k, v in groups_u.items()}
    role_cshas = {k: [cshas[i] for i in v] for k, v in groups_u.items()}
    inter = {f"{a}__{b}": len(set(role_shas[a]) & set(role_shas[b])) for a, b in combinations(role_shas, 2)}
    assert all(v == 0 for v in inter.values()), inter
    role_shas["ood_time_extrap"], role_shas["ood_joint"] = role_shas["id"], role_shas["ood_init_tail"]
    role_cshas["ood_time_extrap"], role_cshas["ood_joint"] = role_cshas["id"], role_cshas["ood_init_tail"]

    save_dict = {
        "t": t,
        "meta_json": np.array(json.dumps(dict(
            task="advection",
            split_seed=split_seed,
            n_excluded_v3=0, n_excluded_v33=0, n_excluded_v40=0, n_excluded_total=0,
            v3_intersection=0, v33_intersection=0, v40_intersection=0,
            role_intersections=inter,
            paired_horizons=True,
            keys=list(groups.keys()),
            time_indices={k: times[k].tolist() for k in groups},
            trajectory_ids={k: [f"adv_beta0.4:{i}" for i in v] for k, v in groups.items()},
            sha256=role_shas,
            coarse_sha256=role_cshas,
        ))),
    }
    with h5py.File(h5_path, "r") as f:
        tensor = f["tensor"]
        save_dict["tamper_raw0"] = np.asarray(tensor[groups["train"][0]], dtype=np.float32)
        save_dict["tamper_coef0"] = np.array([0.4], dtype=np.float32)
        for k, idxs in groups.items():
            raws = np.stack([np.asarray(tensor[i], dtype=np.float32) for i in idxs])
            save_dict[f"ic_{k}"] = raws[:, 0].copy()
            save_dict[f"coef_{k}"] = np.full(len(idxs), 0.4, dtype=np.float32)
            save_dict[f"coarse_{k}"] = project_field(raws, 64, "burgers")
            if k not in ("train", "val"):
                save_dict[f"native_{k}"] = raws[:, times[k]].copy()
    out_p = out_dir / "pdebench_1d_v50_advection_unexposed.npz"
    np.savez(out_p, **save_dict)
    print(f"[EXTRACT OK] advection -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB) | uniq={len(uniq_idx)}/{n_tot}", flush=True)


def extract_unexposed_v50_bundle(
    data_dir: Path, out_dir: Path, *,
    archive_v3: Path, archive_v33: Path, archive_v40: Path,
    tasks=("burgers", "advection", "diffsorp"), sizes=(1200, 240, 200), split_seed=202605,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        if task == "advection":
            extract_advection_bundle(data_dir, out_dir, sizes=sizes, split_seed=split_seed)
            continue
        rows, t, legacy = catalogue(data_dir, task)
        ex_v3 = archive_hashes(archive_v3, task) if archive_v3.is_file() else legacy
        ex_v33 = v33_hashes(archive_v33, task)
        ex_v40 = v33_hashes(archive_v40, task)
        excluded = ex_v3 | ex_v33 | ex_v40
        groups = select_splits(rows, task, excluded, sizes, split_seed)
        unique_roles = {k: {r.sha for r in v} for k, v in groups.items()}
        inter = {f"{a}__{b}": len(unique_roles[a] & unique_roles[b]) for a, b in combinations(unique_roles, 2)}
        all_sel = set.union(*unique_roles.values())
        v3_int, v33_int, v40_int = len(all_sel & ex_v3), len(all_sel & ex_v33), len(all_sel & ex_v40)
        assert v3_int == 0 and v33_int == 0 and v40_int == 0 and all(v == 0 for v in inter.values()), (v3_int, v33_int, v40_int, inter)
        early, late = time_indices(task, t)
        times = {k: early for k in groups}
        if task == "diffsorp":
            for key, src in (("ood_time_extrap", "id"), ("ood_joint", "ood_init_tail")):
                groups[key], times[key] = groups[src], late
        labels = {k: read_labels(v, task, times[k], k not in ("train", "val")) for k, v in groups.items()}
        save_dict = {
            "t": t.astype(np.float32),
            "meta_json": np.array(json.dumps(dict(
                task=task, split_seed=split_seed,
                n_excluded_v3=len(ex_v3), n_excluded_v33=len(ex_v33), n_excluded_v40=len(ex_v40),
                n_excluded_total=len(excluded),
                v3_intersection=v3_int, v33_intersection=v33_int, v40_intersection=v40_int,
                role_intersections=inter, paired_horizons=(task == "diffsorp"),
                keys=list(groups.keys()),
                time_indices={k: times[k].tolist() for k in groups},
                trajectory_ids={k: [r.identity for r in v] for k, v in groups.items()},
                sha256={k: [r.sha for r in v] for k, v in groups.items()},
                coarse_sha256={k: [r.coarse_sha for r in v] for k, v in groups.items()},
            ))),
        }
        r0 = groups["train"][0]
        with h5py.File(r0.file, "r") as f:
            raw0 = np.asarray(f[r0.key]["data"] if task == "diffsorp" else f["tensor"][r0.key], dtype=np.float32).reshape(-1, 1024)
        save_dict["tamper_raw0"] = raw0
        save_dict["tamper_coef0"] = np.array([r0.coef], dtype=np.float32)
        for k, v in groups.items():
            save_dict[f"ic_{k}"] = np.stack([r.initial for r in v]).astype(np.float32)
            save_dict[f"coef_{k}"] = np.array([r.coef for r in v], dtype=np.float32)
            save_dict[f"coarse_{k}"] = labels[k][0].astype(np.float32)
            if labels[k][1] is not None:
                save_dict[f"native_{k}"] = labels[k][1].astype(np.float32)
        out_p = out_dir / f"pdebench_1d_v50_{task}_unexposed.npz"
        np.savez(out_p, **save_dict)
        print(
            f"[EXTRACT OK] {task} -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB) | "
            f"v3={v3_int} v33={v33_int} v40={v40_int} role={sum(inter.values())}",
            flush=True,
        )


def _tamper_check_v50(task: str, raw0: np.ndarray, coef0: np.ndarray, t: np.ndarray, ti: np.ndarray, cfg, mode: str) -> Dict[str, float]:
    raw = raw0[None]
    changed = raw.copy()
    changed[:, 1:] = np.random.default_rng(885).normal(100, 10, changed[:, 1:].shape)
    proj_task = "burgers" if task == "advection" else task
    assert not np.array_equal(project_field(raw[:, ti], 64, proj_task), project_field(changed[:, ti], 64, proj_task))
    if task == "advection":
        feats = [_pack_advection_inputs(x[:, 0], t, ti, cfg, mode) for x in (raw, changed)]
    else:
        feats = [pack_inputs(task, x[:, 0], t, ti, coef0, cfg, mode) for x in (raw, changed)]
    diffs = {k: float(np.abs(feats[0][k] - feats[1][k]).max()) for k in (*INPUTS, "u0")}
    if max(diffs.values()) != 0.0:
        raise ValueError(f"Future-target tampering changed a forward input: {diffs}")
    return diffs


def run_mode_v50(task: str, bundle: dict, meta_b: dict, mode: str, models, seeds, steps: int, batch: int, n_boot: int):
    t = bundle["t"]
    keys = meta_b["keys"]
    times = {k: np.asarray(meta_b["time_indices"][k], dtype=np.int64) for k in keys}
    initial = {k: bundle[f"ic_{k}"] for k in keys}
    coefs = {k: bundle[f"coef_{k}"] for k in keys}
    coarse = {k: bundle[f"coarse_{k}"] for k in keys}
    native_lbl = {k: bundle[f"native_{k}"] for k in keys if f"native_{k}" in bundle}

    is_periodic = task in ("burgers", "advection")
    proj_task = "burgers" if task == "advection" else task
    tr_ic = project_field(initial["train"], 64, proj_task) if mode == "coarse64" else initial["train"]
    if task == "advection":
        fold, configs, full, manifest = _crossfit_advection(
            project_field(initial["train"], 64, "burgers"), coarse["train"], t, times["train"],
            np.array(meta_b["trajectory_ids"]["train"]),
        )
    else:
        tr = (tr_ic, coarse["train"], coefs["train"], np.array(meta_b["trajectory_ids"]["train"]))
        fold, configs, full, manifest = crossfit(task, tr, t, times["train"], 64, projected=(mode == "coarse64"))
    diff = _tamper_check_v50(task, bundle["tamper_raw0"], bundle["tamper_coef0"], t, times["train"], full, mode)

    samples, flat = {}, {}
    for key in keys:
        ti = times[key]
        truth = coarse[key][:, ti]
        def build(ix, cfg):
            if task == "advection":
                return _pack_advection_inputs(initial[key][ix], t, ti, cfg, mode)
            return pack_inputs(task, initial[key][ix], t, ti, coefs[key][ix], cfg, mode)
        if key == "train":
            pieces = [build(fold == i, cfg) for i, cfg in enumerate(configs)]
            order = np.argsort(np.concatenate([np.flatnonzero(fold == i) for i in range(len(configs))]))
            inputs = {k: np.concatenate([p[k] for p in pieces])[order] for k in INPUTS}
        else:
            inputs = build(slice(None), full)
        samples[key] = truth
        thr_task = "burgers" if task == "advection" else task
        data = dict(
            **inputs,
            u_true=truth, y_query=truth, mask=np.ones_like(truth),
            s_query=np.broadcast_to(np.linspace(0, 1, 64, dtype="f4"), truth.shape),
            **extract_profile_regime_labels(truth, *thresholds(thr_task)),
        )
        flat[key] = _to_flat_tensors(data, device)

    meta = dict(
        forcing_ch=2, static_dim=flat["train"]["static_inv"].shape[1], support_dim=flat["train"]["support_vec"].shape[1],
        phys_ch=4, hyst_dim=6, seq_len=8, dilations=(1, 2, 4), hyst_lags=(1, 3, 6), nz=64,
        ic_channel=(mode == "coarse64"),
        conserved_zero_moment=is_periodic,
        periodic_domain=is_periodic,
        periodic_endpoint_dup=is_periodic,
        use_multitask=False,
        use_hyst_gate=False,
        u_scale=1.0, u_shift=0.0, M_mean=2.0, M_shape=4.0,
        huber_beta=0.1, calibrate_gate=True,
    )
    report = dict(
        meta=meta, stage1_oof=manifest, full_prior=full,
        tamper_max_diff=max(diff.values()), tamper_by_input=diff,
        models={}, paired_ci95={},
    )
    held = [k for k in keys if k not in ("train", "val")]
    q = torch.arange(1024, device=device, dtype=torch.float32) / (1024.0 if is_periodic else 1023.0)
    sample_args = (
        flat["val"]["forcing_seq"][:64], flat["val"]["static_inv"][:64], flat["val"]["support_vec"][:64],
        flat["val"]["phys_grid"][:64], flat["val"]["phys_hyst"][:64],
    )
    sample_kw = {"s_query": q.unsqueeze(0).expand(64, -1)}

    families = {}
    for name in models:
        base = "CoReNO" if name == "CoReNO_CoarseInterp" else name
        if name == "FNO_PriorResidual" and "FNO_PriorResidual_FineGrid" in models:
            base = "FNO_PriorResidual_FineGrid"
        families.setdefault(base, []).append(name)

    for base, variants in families.items():
        run_seeds = seeds[:1] if base == "PurePhysics" else seeds
        sums = {m: {k: [np.zeros_like(samples[k], dtype="f8"), np.zeros_like(native_lbl[k], dtype="f8")] for k in held} for m in variants}
        prof_info = dict(parameters=0, trainable_parameters=0, latency_ms_per_batch=0.0, train_sec_mean=0.0)
        train_secs = []
        for m in variants:
            report["models"][m] = dict(
                training_model=base, parameters=0, trainable_parameters=0, latency_ms_per_batch=0.0,
                train_sec_mean=0.0, per_seed={}, ensemble={}, validation={}, gate_reliability={},
            )
        for seed in run_seeds:
            model = None if base == "PurePhysics" else train_one_model_1d_v5(
                base, meta, flat["train"], flat["val"], seed=seed, n_steps=steps, batch_size=batch, lr=1.5e-3, d=96, device=device
            )
            if model is not None:
                train_secs.append(float(model.validation.get("train_sec", 0.0)))
                if seed == run_seeds[0]:
                    prof_info = benchmark_inference_latency(model, sample_args, sample_kw)
            for k in held:
                truth, native = samples[k], native_lbl[k]
                coarse_p, gate = predict(model, flat[k], truth.shape)
                prior = flat[k]["phys_grid"][..., 0].cpu().numpy().reshape(truth.shape)
                native_prior, _ = predict(None, flat[k], native.shape, coords=q)
                fine_ic = flat[k]["static_inv"][:, -1024:] if (base == "FNO_PriorResidual_FineGrid" and mode == "native1024") else None
                for m in variants:
                    row = report["models"][m]
                    row.update(**prof_info)
                    if base == "FNO_PriorResidual_FineGrid":
                        model.fine_grid = (m == "FNO_PriorResidual_FineGrid")
                    if model is not None:
                        row["validation"][seed] = model.validation
                    fine_p, _ = predict(
                        model, flat[k], native.shape, coords=q,
                        coarse_interp_only=(m == "CoReNO_CoarseInterp"), fine_ic=fine_ic, batch=32,
                    )
                    scores = row["per_seed"].setdefault(seed, {}).setdefault(k, {})
                    for i, (res, p_arr, y_arr) in enumerate((("64", coarse_p, truth), ("1024", fine_p, native))):
                        sums[m][k][i] += p_arr
                        tm = trajectory_metrics(p_arr, y_arr, is_periodic and i == 1)
                        tm["summary"].update(zone_localized_metrics(p_arr, y_arr))
                        scores[res] = tm
                        if gate is not None:
                            row["gate_reliability"].setdefault(seed, {}).setdefault(k, {})[res] = field_audit(
                                gate, (prior, native_prior)[i], p_arr, y_arr, meta_b["sha256"][k]
                            )
        t_mean = round(float(np.mean(train_secs)) if train_secs else 0.0, 2)
        for m in variants:
            report["models"][m]["train_sec_mean"] = t_mean
            for k in held:
                ens_k = {}
                for i, (res, y_arr) in enumerate((("64", samples[k]), ("1024", native_lbl[k]))):
                    p_ens = sums[m][k][i] / len(run_seeds)
                    tm = trajectory_metrics(p_ens, y_arr, is_periodic and i == 1)
                    tm["summary"].update(zone_localized_metrics(p_ens, y_arr))
                    ens_k[res] = tm
                report["models"][m]["ensemble"][k] = ens_k
        sp_main = "ood_nu" if task == "burgers" else "ood_joint"
        for m in variants:
            s64 = report["models"][m]["ensemble"][sp_main]["64"]["summary"]
            s1024 = report["models"][m]["ensemble"][sp_main]["1024"]["summary"]
            print(
                f"  [1D v5.0 {task}/{mode}] {m:34s} | {sp_main}: 64={s64['space_time_rmse']:.5f} "
                f"1024={s1024['space_time_rmse']:.5f} Mom1024={s1024['moment_mae']:.2e} "
                f"Quiet1024={s1024['quiet_zone_rmse']:.5f}",
                flush=True,
            )

    if "CoReNO" in models:
        for m in models:
            if m == "CoReNO":
                continue
            for tag in ["ensemble", *seeds]:
                def scores(name):
                    r = report["models"][name]
                    return r["ensemble"] if tag == "ensemble" else r["per_seed"][seeds[0] if name == "PurePhysics" else tag]
                a, b = scores("CoReNO"), scores(m)
                report["paired_ci95"].setdefault(m, {})[tag] = {
                    k: {res: paired_ci(a[k][res], b[k][res], n_boot) for res in ("64", "1024")} for k in held
                }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract_npz_dir", type=Path)
    p.add_argument("--data_dir", type=Path)
    p.add_argument("--bundle_dir", type=Path)
    p.add_argument("--exclude_v3_json", type=Path, default=ARCHIVE)
    p.add_argument("--exclude_v33_json", type=Path, default=ARCHIVE_V33)
    p.add_argument("--exclude_v40_json", type=Path, default=ARCHIVE_V40)
    p.add_argument("--ic_modes", default="coarse64")
    p.add_argument("--tasks", default="burgers,advection,diffsorp")
    p.add_argument("--seeds", default="13,29,47")
    p.add_argument("--n_steps", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--split_seed", type=int, default=202605)
    p.add_argument("--out_json", type=Path, default=ROOT / "results" / "official_pdebench_attribution_v50_report.json")
    a = p.parse_args()

    if a.extract_npz_dir is not None:
        extract_unexposed_v50_bundle(
            a.data_dir, a.extract_npz_dir,
            archive_v3=a.exclude_v3_json, archive_v33=a.exclude_v33_json, archive_v40=a.exclude_v40_json,
            tasks=a.tasks.split(","), split_seed=a.split_seed,
        )
        return

    seeds = list(map(int, a.seeds.split(",")))
    modes = a.ic_modes.split(",")
    report = dict(
        version="5.0",
        status="in_progress",
        unexposed_blind=True,
        split_seed=a.split_seed,
        seeds=seeds,
        n_steps=a.n_steps,
        batch_size=a.batch_size,
        source_sha256={**source_digests(), Path(__file__).name: digest(__file__)},
        n_resamples=10000,
        bootstrap_unit="paired IC",
        contrast="CoReNO minus comparator",
        benchmarks={},
    )
    if a.out_json.is_file():
        prev = json.loads(a.out_json.read_text(encoding="utf-8"))
        report["benchmarks"].update(prev.get("benchmarks", {}))

    for task in a.tasks.split(","):
        models = MODELS_V50_CLOSED if task in ("burgers", "advection") else MODELS_V50_OPEN
        bdir = a.bundle_dir or (ROOT / "cache" / "v50_1d_bundles")
        bp = bdir / f"pdebench_1d_v50_{task}_unexposed.npz"
        if not bp.is_file():
            extract_unexposed_v50_bundle(
                a.data_dir, bdir,
                archive_v3=a.exclude_v3_json, archive_v33=a.exclude_v33_json, archive_v40=a.exclude_v40_json,
                tasks=(task,), split_seed=a.split_seed,
            )
        npz = np.load(bp, allow_pickle=False)
        bundle = {k: npz[k] for k in npz.files}
        meta_b = json.loads(str(bundle["meta_json"]))
        t_rep = report["benchmarks"].get(task, {
            **{k: meta_b[k] for k in (
                "split_seed", "n_excluded_v3", "n_excluded_v33", "n_excluded_v40", "n_excluded_total",
                "v3_intersection", "v33_intersection", "v40_intersection", "role_intersections",
                "paired_horizons", "time_indices", "trajectory_ids", "sha256", "coarse_sha256",
            )},
            "archive_intersection": meta_b["v3_intersection"] + meta_b["v33_intersection"] + meta_b["v40_intersection"],
            "modes": {},
        })
        for mode in modes:
            print(f"\n================ 1D PDEBENCH v5.0: {task} ({mode}) ================", flush=True)
            t_rep["modes"][mode] = run_mode_v50(task, bundle, meta_b, mode, models, seeds, a.n_steps, a.batch_size, 10000)
            report["benchmarks"][task] = t_rep
            save_v50_report(a.out_json, report)
    report["status"] = "complete"
    save_v50_report(a.out_json, report)
    print(f"\n[OK] Saved complete Official PDEBench 1D v5.0 report -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
