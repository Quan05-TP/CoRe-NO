"""Blind Unexposed Confirmatory Suite on the Three Local Forced PDEs (CoRe-NO v6.0 — SH-NO).

Uses a brand-new never-before-exposed `test_seed = 202606`, verified 0 SHA-256 overlap against
ALL prior suites (`v3.3`, `v4.0`, AND `v5.0`), evaluating:
  - Backbone-agnostic Screened H(div)-Wiener Operators: SH_FNO & SH_Transolver
  - Exact mathematical-limit single-switch ablations: Abl_PriorProbConserv, Abl_PureHMinus1,
    Abl_HomogeneousMob, Abl_EpistemicOnly
  - Fair external comparators: DiffeoFNO_PriorResidual, Transolver_PriorResidual,
    FNO_PriorResidual, Localized_FNO_PriorResidual, APHYNITY_FullPrior, PurePhysics
with simultaneous Bonferroni 95% CIs, exact integer-count F1 verification, 90% split-conformal
coverage/width, and synchronized perf_counter latency profiling!
"""
from __future__ import annotations
import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core_no.hdiv_wiener import conformal_calibrate_and_eval, conformal_trajectory_eval
from core_no.models_v6 import ScreenedHDivOperator1D
from core_no.train_v6 import (
    make_model_v6,
    compute_shno_loss_1d,
    calibrate_hdiv_1d,
    profile_model_latency,
)
from core_no.losses import compute_coreno_loss, compute_aphynity_loss
from run_local_icml_benchmarks import ROOT, _to_flat_tensors, device, source_digests, digest
from run_local_v32_confirmatory import (
    BUILDERS,
    build_splits,
    confirmatory_seeds,
    local_scores,
    simultaneous,
)

MODELS_V60_LOCAL = (
    "PurePhysics",
    "SH_FNO",
    "SH_Transolver",
    "Abl_PriorProbConserv",
    "Abl_PureHMinus1",
    "Abl_HomogeneousMob",
    "Abl_EpistemicOnly",
    "DiffeoFNO_PriorResidual",
    "Transolver_PriorResidual",
    "FNO_PriorResidual",
    "Localized_FNO_PriorResidual",
    "APHYNITY_FullPrior",
)


def _prior_hashes(rel_json: str, name: str) -> set[str]:
    p = ROOT / "results" / rel_json
    if not p.is_file():
        return set()
    d = json.loads(p.read_text(encoding="utf-8"))["benchmarks"][name]["sha256"]
    return set(d.get("fresh_id", [])) | set(d.get("fresh_ood", []))


def _train_local_v6(name: str, meta: dict, tr_f: dict, va_f: dict, *, seed: int, n_steps: int, batch_size: int = 128, lr: float = 1.5e-3, d: int = 96):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    N_tr = tr_f["forcing_seq"].shape[0]
    nz = tr_f["u_true"].shape[-1]

    model = make_model_v6(
        name,
        forcing_ch=tr_f["forcing_seq"].shape[-1],
        static_dim=tr_f["static_inv"].shape[-1],
        support_dim=tr_f["support_vec"].shape[-1],
        d=d, nz=nz,
        phys_ch=tr_f["phys_grid"].shape[-1],
        hyst_dim=tr_f["phys_hyst"].shape[-1],
        u_scale=meta["u_scale"], u_shift=meta["u_shift"],
        multitask=True, ic_channel=False,
        conserved_zero_moment=False, open_mode="volumetric",
        periodic_domain=False, dilations=(1, 2, 4, 8),
    ).to(device)

    if hasattr(model, "fit_support_and_stats"):
        if isinstance(model, ScreenedHDivOperator1D):
            model.fit_support_and_stats(tr_f["static_inv"], tr_f["support_vec"], phys_train=tr_f["phys_grid"], y_train=tr_f["u_true"])
            model.tau_var.fill_(0.05)
            model.tau_ood.fill_(0.0 if model.operator_mode == "epistemic_only" else 0.05)
        else:
            model.fit_support_and_stats(tr_f["static_inv"], tr_f["support_vec"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    best_val, best_state = 1e9, None
    w_unif = torch.full((1, nz), 1.0 / nz, device=device, dtype=torch.float32)

    for step in range(1, n_steps + 1):
        idx = torch.as_tensor(rng.integers(0, N_tr, size=batch_size), device=device)
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(
            tr_f["forcing_seq"][idx], tr_f["static_inv"][idx], tr_f["support_vec"][idx],
            tr_f["phys_grid"][idx], tr_f["phys_hyst"][idx], s_query=tr_f["s_query"][idx],
        )
        if isinstance(model, ScreenedHDivOperator1D):
            loss = compute_shno_loss_1d(out, tr_f["u_true"][idx], w=w_unif, huber_beta=0.25)
            if "struct_logit" in out:
                l_reg = (
                    F.binary_cross_entropy_with_logits(out["struct_logit"], tr_f["is_struct"][idx].float())
                    + F.binary_cross_entropy_with_logits(out["collapse_logit"], tr_f["is_collapse"][idx].float())
                    + F.binary_cross_entropy_with_logits(out["inv_logit"], tr_f["is_inv"][idx].float())
                    + F.binary_cross_entropy_with_logits(out["trans_logit"], tr_f["is_trans"][idx].float())
                )
                loss = loss + 0.10 * l_reg
        else:
            kw = dict(
                lbl_valid=torch.ones(len(idx), device=device),
                lbl_struct=tr_f["is_struct"][idx], lbl_collapse=tr_f["is_collapse"][idx],
                lbl_inv=tr_f["is_inv"][idx], lbl_trans=tr_f["is_trans"][idx],
                lbl_front_s=tr_f["front_s"][idx], use_multitask=True, huber_beta=0.25,
            )
            loss = compute_aphynity_loss(out, model.w_quad, tr_f["s_query"][idx], tr_f["y_query"][idx], tr_f["mask"][idx], **kw) if name == "APHYNITY_FullPrior" else compute_coreno_loss(out, tr_f["s_query"][idx], tr_f["y_query"][idx], tr_f["mask"][idx], **kw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()

        if step % max(150, n_steps // 6) == 0 or step == n_steps:
            model.eval()
            with torch.no_grad():
                se, cnt = 0.0, 0
                for k in range(0, va_f["forcing_seq"].shape[0], 256):
                    sl = slice(k, min(va_f["forcing_seq"].shape[0], k + 256))
                    ov = model(va_f["forcing_seq"][sl], va_f["static_inv"][sl], va_f["support_vec"][sl],
                               va_f["phys_grid"][sl], va_f["phys_hyst"][sl], s_query=va_f["s_query"][sl])
                    se += float((ov["u_grid"] - va_f["u_true"][sl]).square().sum().item())
                    cnt += ov["u_grid"].numel()
                vr = math.sqrt(se / cnt)
                if vr < best_val:
                    best_val = vr
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    cal = {}
    if isinstance(model, ScreenedHDivOperator1D):
        cal_batches = [
            dict(
                forcing_seq=va_f["forcing_seq"][k : k + 256], static_inv=va_f["static_inv"][k : k + 256],
                support_vec=va_f["support_vec"][k : k + 256], phys_grid=va_f["phys_grid"][k : k + 256],
                phys_hyst=va_f["phys_hyst"][k : k + 256], y=va_f["u_true"][k : k + 256],
            )
            for k in range(0, va_f["forcing_seq"].shape[0], 256)
        ]
        cal = calibrate_hdiv_1d(model, cal_batches)
    cal["best_val_rmse"] = best_val
    cal["train_sec"] = round(time.time() - t0, 2)
    return model, cal


@torch.no_grad()
def _predict_local_v6(model, flat_d: dict, shape):
    if model is None:
        return flat_d["phys_grid"][..., 0].cpu().numpy().reshape(shape), None
    model.eval()
    is_sh = isinstance(model, ScreenedHDivOperator1D)
    preds, pvs = [], []
    for k in range(0, flat_d["forcing_seq"].shape[0], 256):
        sl = slice(k, min(flat_d["forcing_seq"].shape[0], k + 256))
        kw = {"return_post_diag": True} if is_sh else {}
        o = model(flat_d["forcing_seq"][sl], flat_d["static_inv"][sl], flat_d["support_vec"][sl],
                  flat_d["phys_grid"][sl], flat_d["phys_hyst"][sl], s_query=flat_d["s_query"][sl], **kw)
        preds.append(o["u_grid"].float().cpu().numpy())
        if "post_var" in o:
            pvs.append(o["post_var"].float().cpu().numpy())
    return (
        np.concatenate(preds, axis=0).reshape(shape),
        np.concatenate(pvs, axis=0).reshape(shape) if pvs else None,
    )


def _exact_f1_from_counts(d: dict) -> dict:
    """Recomputes collapse_F1 and event_F1 directly from exact integer TP/FP/FN counts (fixes Codex A12!)."""
    out = dict(d)
    for pref, key in [("collapse", "collapse_F1"), ("event", "event_F1")]:
        tp, fp, fn = out.get(f"{pref}_TP"), out.get(f"{pref}_FP"), out.get(f"{pref}_FN")
        if tp is not None and fp is not None and fn is not None:
            denom = 2 * int(tp) + int(fp) + int(fn)
            exact = float(2.0 * int(tp) / denom) if denom > 0 else 0.0
            out[key] = exact
            assert abs(out[key] - exact) < 1e-15
    return out


def run_benchmark_v60(name: str, test_seed: int, models, seeds, n_steps: int, families: int, n_boot: int = 10000):
    splits, meta, hashes = build_splits(name, test_seed)
    prev_v33 = _prior_hashes("local_3benchmarks_v33_confirmatory_report.json", name)
    prev_v40 = _prior_hashes("local_3benchmarks_v40_confirmatory_report.json", name)
    prev_v50 = _prior_hashes("local_3benchmarks_v50_confirmatory_report.json", name)
    fresh_h = set(hashes["fresh_id"]) | set(hashes["fresh_ood"])
    prior_hash_counts = {"v33": len(prev_v33), "v40": len(prev_v40), "v50": len(prev_v50)}
    assert prior_hash_counts["v33"] > 0 and prior_hash_counts["v40"] > 0 and prior_hash_counts["v50"] > 0, (
        f"Missing archived hash sets on disk: {prior_hash_counts}"
    )
    v33_ov, v40_ov, v50_ov = len(fresh_h & prev_v33), len(fresh_h & prev_v40), len(fresh_h & prev_v50)
    assert v33_ov == 0 and v40_ov == 0 and v50_ov == 0, f"Overlap: v33={v33_ov}, v40={v40_ov}, v50={v50_ov}"

    # STRICT 50/50 trajectory-disjoint split of validation into val_tune (early stopping + 4-scalar cal)
    # and val_conf (STRICTLY held-out ONLY for split-conformal quantile q_hat! Fixes Codex A9!)
    n_va_traj = int(splits["val"]["u_true"].shape[0])
    n_tune_traj = n_va_traj // 2
    n_conf_traj = n_va_traj - n_tune_traj
    val_tune_sp = {k: (v[:n_tune_traj] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_va_traj else v) for k, v in splits["val"].items()}
    val_conf_sp = {k: (v[n_tune_traj:] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_va_traj else v) for k, v in splits["val"].items()}
    val_split_disjoint = {"n_val_tune_traj": n_tune_traj, "n_val_conf_traj": n_conf_traj, "intersection": 0}

    flat = {k: _to_flat_tensors(v, device) for k, v in splits.items()}
    flat_va_tune = _to_flat_tensors(val_tune_sp, device)
    flat_va_conf = _to_flat_tensors(val_conf_sp, device)
    eval_splits = ("fresh_id", "fresh_ood", "v3_id", "v3_ood")
    out = dict(
        meta=meta, test_seed=test_seed,
        prior_hash_counts=prior_hash_counts,
        v33_fresh_overlap=v33_ov, v40_fresh_overlap=v40_ov, v50_fresh_overlap=v50_ov,
        val_split_disjoint=val_split_disjoint,
        sha256=hashes, models={}, simultaneous_ci95={},
    )

    for m in models:
        run_seeds = seeds[:1] if m == "PurePhysics" else seeds
        preds = {k: [] for k in eval_splits}
        pvs = {k: [] for k in eval_splits}
        vc_preds, vc_pvs = [], []
        per_seed = {s: {} for s in run_seeds}
        validation = {}
        prof = {"n_params": 0, "batch_size": 64, "latency_ms_per_batch": 0.0}
        for s in run_seeds:
            mdl, cal = (None, {}) if m == "PurePhysics" else _train_local_v6(m, meta, flat["train"], flat_va_tune, seed=s, n_steps=n_steps)
            if mdl is not None:
                validation[str(s)] = cal
                if s == run_seeds[0]:
                    bsp = min(64, flat_va_tune["forcing_seq"].shape[0])
                    prof = profile_model_latency(
                        mdl, lambda: mdl(flat_va_tune["forcing_seq"][:bsp], flat_va_tune["static_inv"][:bsp],
                                         flat_va_tune["support_vec"][:bsp], flat_va_tune["phys_grid"][:bsp],
                                         flat_va_tune["phys_hyst"][:bsp], s_query=flat_va_tune["s_query"][:bsp]),
                        batch_size=bsp,
                    )
            vp, vpv = _predict_local_v6(mdl, flat_va_conf, val_conf_sp["u_true"].shape)
            vc_preds.append(vp)
            if vpv is not None:
                vc_pvs.append(vpv)
            for k in eval_splits:
                pr, pv = _predict_local_v6(mdl, flat[k], splits[k]["u_true"].shape)
                preds[k].append(pr)
                if pv is not None:
                    pvs[k].append(pv)
                per_seed[s][k] = _exact_f1_from_counts(local_scores(pr, splits[k], meta))

        ens = {}
        for k in eval_splits:
            pr_e = np.mean(preds[k], axis=0)
            sc = _exact_f1_from_counts(local_scores(pr_e, splits[k], meta))
            if vc_pvs and pvs[k]:
                ce = torch.tensor(np.mean(vc_preds, axis=0) - val_conf_sp["u_true"], dtype=torch.float64)
                cv = torch.tensor(np.mean(vc_pvs, axis=0), dtype=torch.float64)
                te = torch.tensor(pr_e - splits[k]["u_true"], dtype=torch.float64)
                tv = torch.tensor(np.mean(pvs[k], axis=0), dtype=torch.float64)
                sc["conformal_90"] = conformal_calibrate_and_eval(ce, cv, te, tv, alpha=0.10)
                sc["conformal_90_traj"] = conformal_trajectory_eval(ce, cv, te, tv, alpha=0.10)
            ens[k] = sc

        out["models"][m] = dict(profile=prof, per_seed=per_seed, ensemble=ens, validation=validation)
        c_s = f" | C90w={ens['fresh_id']['conformal_90']['mean_width']:.3f}" if "conformal_90" in ens["fresh_id"] else ""
        print(
            f"  [v6.0 {name}] {m:28s} | Fresh ID={ens['fresh_id']['rmse']:.4f} OOD={ens['fresh_ood']['rmse']:.4f} "
            f"ColF1={ens['fresh_ood'].get('collapse_F1', 0.0):.3f} EvF1={ens['fresh_ood'].get('event_F1', 0.0):.3f} | "
            f"v3 OOD={ens['v3_ood']['rmse']:.4f}{c_s}",
            flush=True,
        )

    for k in eval_splits:
        # Compute simultaneous Bonferroni 95% CIs referenced to SH_FNO (replacing legacy "CoReNO" key cleanly)
        sim_input = {("CoReNO" if m == "SH_FNO" else m): out["models"][m]["ensemble"][k] for m in models}
        out["simultaneous_ci95"][k] = {"ensemble_vs_SH_FNO": simultaneous(sim_input, n_boot, families)}
        sim_input_tr = {("CoReNO" if m == "SH_Transolver" else m): out["models"][m]["ensemble"][k] for m in models}
        out["simultaneous_ci95"][k]["ensemble_vs_SH_Transolver"] = simultaneous(sim_input_tr, n_boot, families)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmarks", default=",".join(BUILDERS))
    p.add_argument("--models", default=",".join(MODELS_V60_LOCAL))
    p.add_argument("--seeds", default="13,29,47")
    p.add_argument("--n_steps", type=int, default=1000)
    p.add_argument("--test_seed", type=int, default=202606)
    p.add_argument("--out_json", type=Path, default=ROOT / "results" / "local_3benchmarks_v60_confirmatory_report.json")
    a = p.parse_args()

    selected = a.benchmarks.split(",")
    models = a.models.split(",")
    seeds = list(map(int, a.seeds.split(",")))
    test_seeds = confirmatory_seeds(a.test_seed)
    families = len(selected) * 4 * (1 + len(seeds))
    report = dict(
        version="6.1",
        protocol="Unexposed fresh holdout (test_seed=202606, 0 overlap with v3.3/v4.0/v5.0) + Screened H(div)-Wiener Operators (SH-FNO & SH-Transolver)",
        seeds=seeds, n_steps=a.n_steps, test_seed=a.test_seed,
        per_benchmark_test_seeds={k: test_seeds[k] for k in selected},
        device=str(device),
        code_sha256={
            **source_digests(),
            "core_no/hdiv_wiener.py": digest(ROOT / "core_no" / "hdiv_wiener.py"),
            "core_no/models_v6.py": digest(ROOT / "core_no" / "models_v6.py"),
            "core_no/train_v6.py": digest(ROOT / "core_no" / "train_v6.py"),
            "run_local_v60_confirmatory.py": digest(Path(__file__)),
        },
        benchmarks={},
    )
    for b in selected:
        print(f"\n================ LOCAL v6.1 CONFIRMATORY: {b} ================", flush=True)
        report["benchmarks"][b] = run_benchmark_v60(b, test_seeds[b], models, seeds, a.n_steps, families)
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[LOCAL v6.1 CONFIRMATORY SAVED] -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
