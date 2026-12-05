"""Fresh Unexposed-IC 1D Attribution on Official PDEBench HDF5 Trajectories (CoRe-NO v4.0).

Strictly excludes BOTH archived v3 ICs (3,840) AND v3.2/v3.3 ICs (1,840), drawing a brand-new,
100% never-before-exposed 1,840-IC partition from the remaining 4,320 untouched PDEBench ICs
(`v3_intersection == 0`, `v33_intersection == 0`, `role_intersections == 0`, `tamper_max_diff == 0.0`).
Adds `Transolver_PriorResidual` (ICML 2024 Physics-Attention, 14 total attribution rows) and supports
pure-CPU bundle extraction (`--extract_npz`) so S1's GPU stays 100% untouched.
"""
from __future__ import annotations
import argparse
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.common_bench import extract_profile_regime_labels
from pdebench_official.run_pdebench_icml import causal_inputs, crossfit, project_field, thresholds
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
from run_local_icml_benchmarks import _to_flat_tensors, device, train_one_model, source_digests, digest
from run_local_v32_confirmatory import INPUTS, field_audit, predict

MODELS_V40 = (
    "PurePhysics",
    "CoReNO",
    "CoReNO_CoarseInterp",
    "Transolver_PriorResidual",
    "FNO_PriorResidual",
    "FNO_PriorResidual_FineGrid",
    "Localized_FNO_PriorResidual",
    "APHYNITY_FullPrior",
    "DeepONet_PriorResidual",
    "Abl_StaticDistGate",
    "Abl_FixedLambda1",
    "Abl_wo_Action",
    "Abl_wo_Warp",
    "Abl_wo_OrthoProj",
)

ARCHIVE_V33 = ROOT / "results" / "official_pdebench_attribution_v33_report.json"


def save_v40_report(path: Path, report: dict):
    path = Path(path)
    if "v40" not in path.stem or path.is_symlink():
        raise ValueError("Expected a dedicated v40 output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8", suffix=".v40.tmp")
    try:
        with tmp:
            json.dump(report, tmp, allow_nan=False)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def v33_hashes(path: Path, task: str) -> set[str]:
    if not path.is_file():
        return set()
    d = json.loads(path.read_text(encoding="utf-8"))["benchmarks"][task]["sha256"]
    out = set()
    for vals in d.values():
        out.update(vals)
    return out


def extract_unexposed_bundle(data_dir: Path, out_dir: Path, *, archive_v3: Path, archive_v33: Path,
                             tasks=("diffsorp", "burgers"), sizes=(1200, 240, 200), split_seed=202604):
    """Pure-CPU extraction of fresh unexposed 1D PDEBench splits into compact .npz bundles (0% GPU usage!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        rows, t, legacy = catalogue(data_dir, task)
        ex_v3 = archive_hashes(archive_v3, task) if archive_v3.is_file() else legacy
        ex_v33 = v33_hashes(archive_v33, task)
        excluded = ex_v3 | ex_v33
        groups = select_splits(rows, task, excluded, sizes, split_seed)
        unique_roles = {k: {r.sha for r in v} for k, v in groups.items()}
        inter = {f"{a}__{b}": len(unique_roles[a] & unique_roles[b]) for a, b in combinations(unique_roles, 2)}
        all_sel = set.union(*unique_roles.values())
        v3_int = len(all_sel & ex_v3)
        v33_int = len(all_sel & ex_v33)
        assert v3_int == 0 and v33_int == 0 and all(v == 0 for v in inter.values()), (v3_int, v33_int, inter)
        early, late = time_indices(task, t)
        times = {k: early for k in groups}
        if task == "diffsorp":
            for key, src in (("ood_time_extrap", "id"), ("ood_joint", "ood_init_tail")):
                groups[key], times[key] = groups[src], late
        labels = {k: read_labels(v, task, times[k], k not in ("train", "val")) for k, v in groups.items()}
        # Save compact npz with ALL data needed for zero-leakage causal evaluation & tamper audit
        save_dict = {
            "t": t.astype(np.float32),
            "meta_json": np.array(json.dumps(dict(
                task=task,
                split_seed=split_seed,
                n_excluded_v3=len(ex_v3),
                n_excluded_v33=len(ex_v33),
                n_excluded_total=len(excluded),
                v3_intersection=v3_int,
                v33_intersection=v33_int,
                role_intersections=inter,
                paired_horizons=(task == "diffsorp"),
                keys=list(groups.keys()),
                time_indices={k: times[k].tolist() for k in groups},
                trajectory_ids={k: [r.identity for r in v] for k, v in groups.items()},
                sha256={k: [r.sha for r in v] for k, v in groups.items()},
                coarse_sha256={k: [r.coarse_sha for r in v] for k, v in groups.items()},
            ))),
        }
        # Save first train raw trajectory (all frames, 1024 nodes) for future-frame tamper audit
        import h5py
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
        out_p = out_dir / f"pdebench_1d_v40_{task}_unexposed.npz"
        np.savez(out_p, **save_dict)
        print(
            f"[EXTRACT OK] {task} -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB) | "
            f"v3_int={v3_int} v33_int={v33_int} role_int={sum(inter.values())}",
            flush=True,
        )


def tamper_from_raw(task: str, raw0: np.ndarray, coef0: np.ndarray, t: np.ndarray, ti: np.ndarray, cfg, mode: str):
    raw = raw0[None]
    changed = raw.copy()
    changed[:, 1:] = np.random.default_rng(885).normal(100, 10, changed[:, 1:].shape)
    assert not np.array_equal(project_field(raw[:, ti], 64, task), project_field(changed[:, ti], 64, task))
    features = [pack_inputs(task, x[:, 0], t, ti, coef0, cfg, mode) for x in (raw, changed)]
    diffs = {k: float(np.abs(features[0][k] - features[1][k]).max()) for k in (*INPUTS, "u0")}
    if max(diffs.values()) != 0:
        raise ValueError(f"Future-target tampering changed a forward input: {diffs}")
    return diffs


def run_mode_v40(task: str, bundle: dict, meta_b: dict, mode: str, models, seeds, steps: int, batch: int, n_boot: int):
    t = bundle["t"]
    keys = meta_b["keys"]
    times = {k: np.asarray(meta_b["time_indices"][k], dtype=np.int64) for k in keys}
    initial = {k: bundle[f"ic_{k}"] for k in keys}
    coefs = {k: bundle[f"coef_{k}"] for k in keys}
    coarse = {k: bundle[f"coarse_{k}"] for k in keys}
    native_lbl = {k: bundle[f"native_{k}"] for k in keys if f"native_{k}" in bundle}

    tr_ic = project_field(initial["train"], 64, task) if mode == "coarse64" else initial["train"]
    tr = (tr_ic, coarse["train"], coefs["train"], np.array(meta_b["trajectory_ids"]["train"]))
    fold, configs, full, manifest = crossfit(task, tr, t, times["train"], 64, projected=(mode == "coarse64"))
    diff = tamper_from_raw(task, bundle["tamper_raw0"], bundle["tamper_coef0"], t, times["train"], full, mode)

    samples, flat = {}, {}
    for key in keys:
        ti = times[key]
        truth = coarse[key][:, ti]
        def build(ix, cfg):
            return pack_inputs(task, initial[key][ix], t, ti, coefs[key][ix], cfg, mode)
        if key == "train":
            pieces = [build(fold == i, cfg) for i, cfg in enumerate(configs)]
            order = np.argsort(np.concatenate([np.flatnonzero(fold == i) for i in range(len(configs))]))
            inputs = {k: np.concatenate([p[k] for p in pieces])[order] for k in INPUTS}
        else:
            inputs = build(slice(None), full)
        samples[key] = truth
        data = dict(
            **inputs,
            u_true=truth,
            y_query=truth,
            mask=np.ones_like(truth),
            s_query=np.broadcast_to(np.linspace(0, 1, 64, dtype="f4"), truth.shape),
            **extract_profile_regime_labels(truth, *thresholds(task)),
        )
        flat[key] = _to_flat_tensors(data, device)

    meta = dict(
        forcing_ch=2,
        static_dim=flat["train"]["static_inv"].shape[1],
        support_dim=6,
        phys_ch=4,
        hyst_dim=6,
        seq_len=8,
        dilations=(1, 2, 4),
        hyst_lags=(1, 3, 6),
        nz=64,
        ic_channel=True,
        projection_fp32=True,
        conserved_zero_moment=(task == "burgers"),
        u_scale=1.0,
        u_shift=0.0,
        M_mean=2.0,
        M_shape=2.0,
        use_var_floor_grid=True,
    )
    report = dict(
        meta=meta,
        stage1_oof=manifest,
        full_prior=full,
        tamper_max_diff=max(diff.values()),
        tamper_by_input=diff,
        models={},
        paired_ci95={},
    )
    held = [k for k in keys if k not in ("train", "val")]
    q = torch.arange(1024, device=device, dtype=torch.float32) / (1024 if task == "burgers" else 1023)
    families = {}
    for name in models:
        base = "CoReNO" if name == "CoReNO_CoarseInterp" else name
        if name == "FNO_PriorResidual" and "FNO_PriorResidual_FineGrid" in models:
            base = "FNO_PriorResidual_FineGrid"
        families.setdefault(base, []).append(name)

    for base, variants in families.items():
        run_seeds = seeds[:1] if base == "PurePhysics" else seeds
        sums = {m: {k: [np.zeros_like(samples[k], dtype="f8"), np.zeros_like(native_lbl[k], dtype="f8")] for k in held} for m in variants}
        n_params = 0
        for m in variants:
            report["models"][m] = dict(training_model=base, parameters=0, per_seed={}, ensemble={}, validation={}, gate_reliability={})
        for seed in run_seeds:
            model = None if base == "PurePhysics" else train_one_model(base, meta, flat["train"], flat["val"], seed, steps, batch)
            if model is not None:
                n_params = int(sum(p.numel() for p in model.parameters()))
            for k in held:
                truth, native = samples[k], native_lbl[k]
                coarse_p, gate = predict(model, flat[k], truth.shape)
                prior = flat[k]["phys_grid"][..., 0].cpu().numpy().reshape(truth.shape)
                native_prior, _ = predict(None, flat[k], native.shape, coords=q)
                fine_ic = flat[k]["static_inv"][:, 2:1026] if (base == "FNO_PriorResidual_FineGrid" and mode == "native1024") else None
                for m in variants:
                    row = report["models"][m]
                    row["parameters"] = n_params
                    if base == "FNO_PriorResidual_FineGrid":
                        model.fine_grid = (m == "FNO_PriorResidual_FineGrid")
                    if model is not None:
                        row["validation"][seed] = model.validation
                    fine_p, _ = predict(model, flat[k], native.shape, coords=q, coarse_interp_only=(m == "CoReNO_CoarseInterp"),
                                        fine_ic=fine_ic, batch=32)
                    scores = row["per_seed"].setdefault(seed, {}).setdefault(k, {})
                    for i, (res, p_arr, y_arr) in enumerate((("64", coarse_p, truth), ("1024", fine_p, native))):
                        sums[m][k][i] += p_arr
                        scores[res] = trajectory_metrics(p_arr, y_arr, task == "burgers" and i == 1)
                        if gate is not None:
                            row["gate_reliability"].setdefault(seed, {}).setdefault(k, {})[res] = field_audit(
                                gate, (prior, native_prior)[i], p_arr, y_arr, meta_b["sha256"][k]
                            )
        for m in variants:
            for k in held:
                report["models"][m]["ensemble"][k] = {
                    res: trajectory_metrics(sums[m][k][i] / len(run_seeds), y_arr, task == "burgers" and i == 1)
                    for i, (res, y_arr) in enumerate((("64", samples[k]), ("1024", native_lbl[k])))
                }
        sp_main = "ood_joint" if task == "diffsorp" else "ood_nu"
        for m in variants:
            e64 = report["models"][m]["ensemble"][sp_main]["64"]["summary"]["space_time_rmse"]
            e1024 = report["models"][m]["ensemble"][sp_main]["1024"]["summary"]["space_time_rmse"]
            print(f"  [1D v4.0 {task}/{mode}] {m:28s} | {sp_main}: 64={e64:.5f}  1024={e1024:.5f}", flush=True)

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
    p.add_argument("--extract_npz_dir", type=Path, help="If set with --data_dir, extract fresh unexposed .npz bundles (CPU-only) and exit")
    p.add_argument("--data_dir", type=Path)
    p.add_argument("--bundle_dir", type=Path, help="Directory with pre-extracted pdebench_1d_v40_<task>_unexposed.npz")
    p.add_argument("--exclude_v3_json", type=Path, default=ARCHIVE)
    p.add_argument("--exclude_v33_json", type=Path, default=ARCHIVE_V33)
    p.add_argument("--ic_modes", default="coarse64,native1024")
    p.add_argument("--tasks", default="diffsorp,burgers")
    p.add_argument("--models", default=",".join(MODELS_V40))
    p.add_argument("--seeds", default="13,29,47")
    p.add_argument("--n_steps", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--split_seed", type=int, default=202604)
    p.add_argument("--out_json", type=Path, default=ROOT / "results" / "official_pdebench_attribution_v40_report.json")
    a = p.parse_args()

    if a.extract_npz_dir is not None:
        assert a.data_dir is not None, "--data_dir required for --extract_npz_dir"
        extract_unexposed_bundle(
            a.data_dir, a.extract_npz_dir,
            archive_v3=a.exclude_v3_json, archive_v33=a.exclude_v33_json,
            tasks=a.tasks.split(","), split_seed=a.split_seed,
        )
        return

    seeds = list(map(int, a.seeds.split(",")))
    models = a.models.split(",")
    modes = a.ic_modes.split(",")
    report = dict(
        version="4.0",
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
    for task in a.tasks.split(","):
        if a.bundle_dir is not None:
            npz = np.load(a.bundle_dir / f"pdebench_1d_v40_{task}_unexposed.npz", allow_pickle=False)
            bundle = {k: npz[k] for k in npz.files}
            meta_b = json.loads(str(bundle["meta_json"]))
        else:
            tmp_dir = ROOT / "cache" / "v40_1d_bundles"
            extract_unexposed_bundle(
                a.data_dir, tmp_dir,
                archive_v3=a.exclude_v3_json, archive_v33=a.exclude_v33_json,
                tasks=(task,), split_seed=a.split_seed,
            )
            npz = np.load(tmp_dir / f"pdebench_1d_v40_{task}_unexposed.npz", allow_pickle=False)
            bundle = {k: npz[k] for k in npz.files}
            meta_b = json.loads(str(bundle["meta_json"]))
        t_rep = {
            **{k: meta_b[k] for k in (
                "split_seed", "n_excluded_v3", "n_excluded_v33", "n_excluded_total",
                "v3_intersection", "v33_intersection", "role_intersections", "paired_horizons",
                "time_indices", "trajectory_ids", "sha256", "coarse_sha256",
            )},
            "archive_intersection": meta_b["v3_intersection"] + meta_b["v33_intersection"],
            "modes": {},
        }
        for mode in modes:
            t_rep["modes"][mode] = run_mode_v40(task, bundle, meta_b, mode, models, seeds, a.n_steps, a.batch_size, 10000)
            report["benchmarks"][task] = t_rep
            save_v40_report(a.out_json, report)
    report["status"] = "complete"
    save_v40_report(a.out_json, report)
    print(f"[OK] Saved complete Official PDEBench 1D v4.0 report -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
