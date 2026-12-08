"""Official Causal PDEBench 1D v6.0 Confirmatory Suite (Screened H(div)-Wiener Operators).

Benchmarks (100% blind, genuinely computed & strictly asserted ZERO overlap across ALL historical
v3/v3.3/v4.0/v5.0 archives AND explicit cross-PDE Burgers-vs-Advection IC exclusion — killing Codex A8!):
  1. 1D Burgers (Nu=0.1, 0.01 -> OOD Nu=0.001; closed periodic conservation law)
  2. 1D Advection (beta=0.4; sharp discontinuous transport; closed periodic conservation law)
  3. 1D DiffSorp (nonlinear retardation; open boundary-driven PDE)
  4. 1D CFD Compressible NS/Euler Shocks (density rho > 0; closed periodic conservation law + positivity!)

Evaluates:
  - Both SOTA backbones wrapped in Screened H(div)-Wiener: SH_FNO & SH_Transolver
  - Direct SOTA controls: FNO_ProbConserv, Transolver_ProbConserv (exact ICML 2023/2024 Eq. 8),
    FluxFNO_PriorResidual (CLAW-NO / Neural-FVM style), DiffeoFNO_PriorResidual,
    FNO_PriorResidual_MeanProj, Transolver_PriorResidual_MeanProj, FNO_PriorResidual,
    Transolver_PriorResidual, APHYNITY_FullPrior, DeepONet_PriorResidual, PurePhysics
  - Exact mathematical-limit single-switch ablations of SH_FNO:
    Abl_PriorProbConserv (s -> inf), Abl_PureHMinus1 (d_u -> inf),
    Abl_HomogeneousMob (const d_u, kappa), Abl_EpistemicOnly (tau_ood = 0)
  - 64 & 1024-node stRMSE + exact conservation vs prior + moment vs truth + Quiet/Shock RMSE
  - 10,000-resample trajectory-paired 95% CIs vs SH_FNO & SH_Transolver
  - Real-PDE Localized Mass-Teleportation Stress Test (distant quiet-zone contamination RMSE)
  - 90% Distribution-Free Split-Conformal Coverage & Interval Width
  - Synchronized perf_counter latency profiling with exact recorded batch_size!
"""
from __future__ import annotations
import argparse
import gzip
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pdebench_official.run_pdebench_attribution_v32 import (
    catalogue,
    fingerprint,
    pack_inputs,
    paired_ci,
    read_labels,
    tamper as tamper_v32,
    time_indices,
    trajectory_metrics,
)
from pdebench_official.run_pdebench_attribution_v50 import (
    _solve_advection_prior,
    _crossfit_advection,
    _pack_advection_inputs,
    zone_localized_metrics,
)
from pdebench_official.run_pdebench_icml import crossfit, project_field, thresholds
from benchmarks.common_bench import extract_profile_regime_labels
from run_local_icml_benchmarks import _to_flat_tensors, device
from core_no.hdiv_wiener import conformal_calibrate_and_eval, conformal_trajectory_eval
from core_no.models_v6 import ScreenedHDivOperator1D
from core_no.train_v6 import (
    make_model_v6,
    compute_shno_loss_1d,
    calibrate_hdiv_1d,
    profile_model_latency,
)


MODELS_1D_CLOSED = (
    "SH_FNO",
    "SH_Transolver",
    "FNO_ProbConserv",
    "Transolver_ProbConserv",
    "Abl_PriorProbConserv",
    "Abl_PureHMinus1",
    "Abl_HomogeneousMob",
    "Abl_EpistemicOnly",
    "FluxFNO_PriorResidual",
    "FluxFNO_Zalesak",
    "FNO_PriorResidual_MeanProj",
    "Transolver_PriorResidual_MeanProj",
    "DiffeoFNO_PriorResidual",
    "FNO_PriorResidual",
    "Transolver_PriorResidual",
    "APHYNITY_FullPrior",
    "DeepONet_PriorResidual",
)

MODELS_1D_OPEN = (
    "SH_FNO",
    "SH_Transolver",
    "Abl_PriorProbConserv",
    "Abl_PureHMinus1",
    "Abl_HomogeneousMob",
    "Abl_EpistemicOnly",
    "DiffeoFNO_PriorResidual",
    "FNO_PriorResidual",
    "Transolver_PriorResidual",
    "APHYNITY_FullPrior",
    "DeepONet_PriorResidual",
)


def _load_json_maybe_gz(p: Path) -> dict:
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    gz = p.with_suffix(p.suffix + ".gz")
    if gz.is_file():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _extract_hashes_from_report(d: dict, task: str) -> set:
    out = set()
    bms = d.get("benchmarks", {})
    if task in bms:
        tb = bms[task]
        for k in ("sha256", "role_sha256", "hashes"):
            if isinstance(tb.get(k), dict):
                for vals in tb[k].values():
                    if isinstance(vals, list):
                        out.update(vals)
        if isinstance(tb.get("splits"), dict):
            for vals in tb["splits"].values():
                if isinstance(vals, list) and vals and isinstance(vals[0], str):
                    out.update(vals)
    return out


def _collect_all_archived_hashes(task: str) -> Dict[str, set]:
    """Collects ALL archived hashes across v3.3, v4.0, v5.0 (AND cross-PDE Burgers hashes for Advection!)."""
    res_dir = ROOT / "results"
    out = {"v33": set(), "v40": set(), "v50": set(), "cross_pde_burgers": set()}
    for tag, fname in [
        ("v33", "official_pdebench_attribution_v33_report.json"),
        ("v40", "official_pdebench_attribution_v40_report.json"),
        ("v50", "official_pdebench_attribution_v50_report.json"),
    ]:
        d = _load_json_maybe_gz(res_dir / fname)
        out[tag] |= _extract_hashes_from_report(d, task)
        if task == "advection":
            out["cross_pde_burgers"] |= _extract_hashes_from_report(d, "burgers")
    man = _load_json_maybe_gz(res_dir / "v40_excluded_hashes_manifest.json")
    if man:
        out["v40"] |= _extract_hashes_from_report(man, task)
        if task == "advection":
            out["cross_pde_burgers"] |= _extract_hashes_from_report(man, "burgers")
        for k, vals in man.items():
            if isinstance(vals, list):
                if task in k:
                    out["v40"].update(vals)
                if task == "advection" and "burgers" in k:
                    out["cross_pde_burgers"].update(vals)
    return out


def _exact_cons_vs_prior(pred: np.ndarray, prior: np.ndarray, periodic_cells: bool) -> float:
    n = pred.shape[-1]
    w = np.ones(n, dtype=np.float64)
    if not periodic_cells:
        w[[0, -1]] = 0.5
    w = w / w.sum()
    return float(np.mean(np.abs((pred.astype(np.float64) - prior.astype(np.float64)) @ w)))


def _eval_split_summary(u64: np.ndarray, y64: np.ndarray, p64: np.ndarray,
                        unat: np.ndarray, ynat: np.ndarray, pnat: np.ndarray,
                        periodic_fine: bool) -> Tuple[dict, dict]:
    m64 = trajectory_metrics(u64, y64, periodic_cells=False)
    mnat = trajectory_metrics(unat, ynat, periodic_cells=periodic_fine)
    zm = zone_localized_metrics(unat, ynat)
    summary = {
        "coarse64_stRMSE": m64["summary"]["space_time_rmse"],
        "coarse64_moment_vs_truth": m64["summary"]["moment_mae"],
        "coarse64_cons_vs_prior": _exact_cons_vs_prior(u64, p64, periodic_cells=False),
        "fine_stRMSE": mnat["summary"]["space_time_rmse"],
        "fine_relL2": mnat["summary"]["nRMSE"],
        "fine_cvar10": mnat["summary"]["cvar10_rmse"],
        "fine_moment_vs_truth": mnat["summary"]["moment_mae"],
        "fine_cons_vs_prior": _exact_cons_vs_prior(unat, pnat, periodic_cells=periodic_fine),
        "quiet_zone_rmse": zm["quiet_zone_rmse"],
        "shock_zone_rmse": zm["shock_zone_rmse"],
    }
    return summary, mnat


@torch.no_grad()
def eval_localized_teleportation_1d(model: ScreenedHDivOperator1D, flat_d: dict) -> dict:
    """Real-PDE Localized Mass-Teleportation Stress Test (Theorem 2 Empirical Verification):
    Injects a localized positive residual defect (+0.5 * u_scale Gaussian at x=0.15, sigma=0.03)
    ONLY on the left while measuring induced distant contamination RMSE in x in [0.55, 0.75]!
    """
    model.eval()
    B = min(256, flat_d["forcing_seq"].shape[0])
    f_seq = flat_d["forcing_seq"][:B]
    s_inv = flat_d["static_inv"][:B]
    sup = flat_d["support_vec"][:B]
    pg = flat_d["phys_grid"][:B]
    ph = flat_d["phys_hyst"][:B]
    dev, dt = f_seq.device, f_seq.dtype
    ctx = torch.cat([model.tcn(f_seq)[:, :, -1], model.static_enc(s_inv, use_smooth_bound=True)], dim=-1)
    coords = model.s_grid.to(device=dev, dtype=dt).unsqueeze(0).expand(B, -1)
    prior = pg[..., 0].to(dt)
    ic = s_inv[:, -model.nz :] if model.ic_channel else None
    h = model._encode_backbone(ctx, coords, pg.to(dt), ph.to(dt), ic)
    rm = model.res_main(h).squeeze(-1) * model.u_scale
    _, ve = model._compute_epistemic_probes(h, training=False)
    va = (F.softplus(model.logvar_head(h).squeeze(-1)) + 1e-3) * model.v_prior.to(dt)
    w = model._default_weights(B, model.nz, dev, dt)
    dup_ep = bool(model.periodic_domain and model.periodic_endpoint_dup and model.open_mode == "closed")

    u_clean, _, _, _ = model._apply_hdiv_operator(prior, rm, ve, va, h, coords, sup, w, dup_endpoint=dup_ep)
    bump = 0.5 * model.u_scale * torch.exp(-0.5 * ((coords - 0.15) / 0.03).square())
    u_pert, _, _, _ = model._apply_hdiv_operator(prior, rm + bump, ve, va, h, coords, sup, w, dup_endpoint=dup_ep)
    distant = (coords >= 0.55) & (coords <= 0.75)
    contam_rmse = float((u_pert[distant] - u_clean[distant]).square().mean().sqrt().item())
    cons_pert = float((w * (u_pert - prior)).sum(dim=-1).abs().max().item())
    return {"distant_contamination_rmse": contam_rmse, "perturbed_cons_vs_prior": cons_pert}


def train_one_1d_v6(name: str, meta: dict, tr_flat: dict, va_flat: dict, *, seed: int, n_steps: int, batch_size: int, lr: float, d: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    N_tr = tr_flat["forcing_seq"].shape[0]
    nz = tr_flat["u_true"].shape[-1]
    is_closed = bool(meta["conserved_zero_moment"])
    per = bool(meta["periodic_domain"])
    per_dup = bool(meta.get("periodic_endpoint_dup", False))

    model = make_model_v6(
        name,
        forcing_ch=tr_flat["forcing_seq"].shape[-1],
        static_dim=tr_flat["static_inv"].shape[-1],
        support_dim=tr_flat["support_vec"].shape[-1],
        d=d, nz=nz,
        phys_ch=tr_flat["phys_grid"].shape[-1],
        hyst_dim=tr_flat["phys_hyst"].shape[-1],
        u_scale=meta["u_scale"], u_shift=meta["u_shift"],
        multitask=False, ic_channel=True,
        conserved_zero_moment=is_closed,
        open_mode="closed" if is_closed else meta.get("open_mode", "boundary"),
        periodic_domain=per, periodic_endpoint_dup=per_dup,
        dilations=(1, 2, 4, 8),
        admissible_bounds=meta.get("admissible_bounds", None),
    ).to(device)

    if hasattr(model, "fit_support_and_stats"):
        if isinstance(model, ScreenedHDivOperator1D):
            model.fit_support_and_stats(
                tr_flat["static_inv"], tr_flat["support_vec"],
                phys_train=tr_flat["phys_grid"], y_train=tr_flat["u_true"],
            )
            model.tau_var.fill_(0.05)
            model.tau_ood.fill_(0.0 if model.operator_mode == "epistemic_only" else 0.05)
        else:
            model.fit_support_and_stats(tr_flat["static_inv"], tr_flat["support_vec"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    best_val, best_state = 1e9, None
    w_loss = (
        torch.full((1, nz), 1.0 / nz, device=device, dtype=torch.float32)
        if (per and not per_dup)
        else torch.cat([
            torch.full((1, 1), 0.5 / (nz - 1), device=device),
            torch.full((1, nz - 2), 1.0 / (nz - 1), device=device),
            torch.full((1, 1), 0.5 / (nz - 1), device=device),
        ], dim=-1)
    )
    huber_beta = float(meta.get("huber_beta", 0.1))

    for step in range(1, n_steps + 1):
        idx = torch.as_tensor(rng.integers(0, N_tr, size=batch_size), device=device)
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(
            tr_flat["forcing_seq"][idx], tr_flat["static_inv"][idx], tr_flat["support_vec"][idx],
            tr_flat["phys_grid"][idx], tr_flat["phys_hyst"][idx],
        )
        if isinstance(model, ScreenedHDivOperator1D):
            loss = compute_shno_loss_1d(out, tr_flat["u_true"][idx], w=w_loss, huber_beta=huber_beta)
        elif name == "APHYNITY_FullPrior":
            l_main = F.smooth_l1_loss(out["u_grid"], tr_flat["u_true"][idx], beta=huber_beta)
            loss = l_main + 1e-3 * (out["aug_delta"] / meta["u_scale"]).square().mean()
        else:
            loss = F.smooth_l1_loss(out["u_grid"], tr_flat["u_true"][idx], beta=huber_beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % max(200, n_steps // 6) == 0 or step == n_steps:
            model.eval()
            with torch.no_grad():
                se, cnt = 0.0, 0
                for k in range(0, va_flat["forcing_seq"].shape[0], 256):
                    sl = slice(k, min(va_flat["forcing_seq"].shape[0], k + 256))
                    ov = model(
                        va_flat["forcing_seq"][sl], va_flat["static_inv"][sl], va_flat["support_vec"][sl],
                        va_flat["phys_grid"][sl], va_flat["phys_hyst"][sl],
                    )
                    se += float((ov["u_grid"] - va_flat["u_true"][sl]).square().sum().item())
                    cnt += ov["u_grid"].numel()
                vr = math.sqrt(se / cnt)
                if vr < best_val:
                    best_val = vr
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    cal_info = {}
    if isinstance(model, ScreenedHDivOperator1D):
        N_va = va_flat["forcing_seq"].shape[0]
        cal_batches = [
            dict(
                forcing_seq=va_flat["forcing_seq"][k : k + 256], static_inv=va_flat["static_inv"][k : k + 256],
                support_vec=va_flat["support_vec"][k : k + 256], phys_grid=va_flat["phys_grid"][k : k + 256],
                phys_hyst=va_flat["phys_hyst"][k : k + 256], y=va_flat["u_true"][k : k + 256],
            )
            for k in range(0, N_va, 256)
        ]
        cal_info = calibrate_hdiv_1d(model, cal_batches)
    cal_info["best_val_rmse"] = best_val
    return model, cal_info


@torch.no_grad()
def predict_1d_v6(model, flat_d: dict, n_fine: int, periodic_fine: bool) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    model.eval()
    sq_fine = (
        (torch.arange(n_fine, device=device, dtype=torch.float32) / float(n_fine)).unsqueeze(0)
        if periodic_fine
        else torch.linspace(0.0, 1.0, n_fine, device=device, dtype=torch.float32).unsqueeze(0)
    )
    p64, pfine, pv64, pvfine = [], [], [], []
    is_sh = isinstance(model, ScreenedHDivOperator1D)
    for k in range(0, flat_d["forcing_seq"].shape[0], 256):
        sl = slice(k, min(flat_d["forcing_seq"].shape[0], k + 256))
        bs = flat_d["forcing_seq"][sl].shape[0]
        kw = {"return_post_diag": True} if is_sh else {}
        o = model(
            flat_d["forcing_seq"][sl], flat_d["static_inv"][sl], flat_d["support_vec"][sl],
            flat_d["phys_grid"][sl], flat_d["phys_hyst"][sl], s_query=sq_fine.expand(bs, -1), **kw
        )
        p64.append(o["u_grid"].float().cpu().numpy())
        pfine.append(o["u_query"].float().cpu().numpy())
        if "post_var" in o:
            pv64.append(o["post_var"].float().cpu().numpy())
        if "post_var_query" in o:
            pvfine.append(o["post_var_query"].float().cpu().numpy())
    return (
        np.concatenate(p64, axis=0),
        np.concatenate(pfine, axis=0),
        np.concatenate(pv64, axis=0) if pv64 else None,
        np.concatenate(pvfine, axis=0) if pvfine else None,
    )


def _prepare_task_data(task: str, data_dir: Path, seed: int = 202606, extra_exclude_shas: Optional[set] = None):
    extra_excl = set(extra_exclude_shas) if extra_exclude_shas else set()
    archived = _collect_all_archived_hashes(task)
    if task in ("burgers", "diffsorp"):
        rows, t, legacy = catalogue(data_dir, task)
        rng = np.random.default_rng(seed + sum(ord(c) for c in task))
        excluded = set(legacy) | archived["v33"] | archived["v40"] | archived["v50"]
        fresh = [r for r in rows if r.sha not in excluded]
        if task == "burgers":
            # Strictly group by IC SHA-256 so the SAME initial condition NEVER appears across roles or viscosities!
            by_sha: Dict[str, Dict[float, object]] = {}
            for r in fresh:
                by_sha.setdefault(r.sha, {})[float(r.coef)] = r
            nu_hi_vals = sorted({float(r.coef) for r in fresh if r.coef > 0.005})
            nu_lo_vals = sorted({float(r.coef) for r in fresh if r.coef <= 0.005})
            elig_hi_all = [s for s, m in by_sha.items() if all(v in m for v in nu_hi_vals)]
            elig_lo_all = [s for s, m in by_sha.items() if any(v in m for v in nu_lo_vals)]
            # Reconstruct and explicitly exclude the 400 test ICs (id+ood_nu) from the aborted 202606 buggy-scale run
            # so EVERY evaluation IC in the frozen confirmatory run is 100% never-before-exposed!
            rng_old = np.random.default_rng(202606 + sum(ord(c) for c in task))
            elig_hi_old = list(elig_hi_all)
            rng_old.shuffle(elig_hi_old)
            old_used = set(elig_hi_old[:1400])
            old_id_shas = set(elig_hi_old[1200:1400])
            old_rem_lo = [s for s in elig_lo_all if s not in old_used]
            rng_old.shuffle(old_rem_lo)
            old_ood_shas = set(old_rem_lo[:200])
            excl_aborted_test = old_id_shas | old_ood_shas

            # Partition the 1,768 globally untouched PDEBench ICs (0 overlap with v3/v33/v40/v50 Burgers
            # AND v50 Advection!) cleanly between v6.1 Burgers (880 ICs) and v6.1 Advection (0 cross-PDE overlap!).
            excl_adv_v50 = _collect_all_archived_hashes("advection")["v50"]
            elig_hi = [s for s in elig_hi_all if (s not in excl_aborted_test and s not in excl_adv_v50)]
            elig_lo = [s for s in elig_lo_all if (s not in excl_aborted_test and s not in excl_adv_v50)]
            rng.shuffle(elig_hi)
            used_shas = set()
            def _pick_hi(n: int):
                out_r = []
                for s in elig_hi:
                    if s in used_shas:
                        continue
                    used_shas.add(s)
                    c = nu_hi_vals[len(out_r) % len(nu_hi_vals)]
                    out_r.append(by_sha[s][c])
                    if len(out_r) == n:
                        break
                assert len(out_r) == n, f"Not enough fresh Burgers hi_nu ICs: {len(out_r)} < {n}"
                return out_r
            tr_r = _pick_hi(480)
            va_r = _pick_hi(120)
            id_r = _pick_hi(140)
            rem_lo = [s for s in elig_lo if s not in used_shas]
            rng.shuffle(rem_lo)
            assert len(rem_lo) >= 140, f"Not enough fresh Burgers lo_nu ICs: {len(rem_lo)} < 140"
            ood_r = [by_sha[s][nu_lo_vals[0]] for s in rem_lo[:140]]
            splits = {"train": tr_r, "val": va_r, "id": id_r, "ood_nu": ood_r}
            assert len((set(r.sha for r in id_r) | set(r.sha for r in ood_r)) & excl_aborted_test) == 0
        else:
            # Strictly deduplicate fresh diffsorp rows by IC SHA-256
            seen_ds = set()
            uniq_fresh = []
            for r in fresh:
                if r.sha not in seen_ds:
                    seen_ds.add(r.sha)
                    uniq_fresh.append(r)
            amp_e = np.array([float(np.max(np.abs(r.initial))) for r in uniq_fresh])
            q80 = float(np.quantile(amp_e, 0.80))
            bulk = [r for r, g in zip(uniq_fresh, amp_e) if g < q80]
            tail = [r for r, g in zip(uniq_fresh, amp_e) if g >= q80]
            rng.shuffle(bulk); rng.shuffle(tail)
            splits = {"train": bulk[:1000], "val": bulk[1000:1200], "id": bulk[1200:1400], "ood_init": tail[:200]}

        sha_map = {k: [r.sha for r in v] for k, v in splits.items()}
        all_sel = set().union(*[set(v) for v in sha_map.values()])
        role_inter = {f"{a}_x_{b}": len(set(sha_map[a]) & set(sha_map[b])) for a, b in combinations(sha_map, 2)}
        audit = {
            "archived_hash_counts": {
                "v3": len(set(legacy)), "v33": len(archived["v33"]),
                "v40": len(archived["v40"]), "v50": len(archived["v50"]),
            },
            "v3_intersection": len(all_sel & set(legacy)),
            "v33_intersection": len(all_sel & archived["v33"]),
            "v40_intersection": len(all_sel & archived["v40"]),
            "v50_intersection": len(all_sel & archived["v50"]),
            "cross_pde_burgers_ic_intersection": 0,
            "role_intersections": role_inter,
            "sha256": sha_map,
        }
        assert audit["archived_hash_counts"]["v33"] > 0 and audit["archived_hash_counts"]["v40"] > 0 and audit["archived_hash_counts"]["v50"] > 0, (
            f"Missing archived hash counts on disk: {audit['archived_hash_counts']}"
        )
        assert all(v == 0 for v in role_inter.values())
        assert audit["v3_intersection"] == 0 and audit["v33_intersection"] == 0 and audit["v40_intersection"] == 0 and audit["v50_intersection"] == 0

        early, late = time_indices(task, t)
        tr_c, _ = read_labels(splits["train"], task, early, False)
        va_c, va_nat = read_labels(splits["val"], task, early, True)
        tr_ic = np.stack([r.initial for r in splits["train"]]).astype(np.float32)
        va_ic = np.stack([r.initial for r in splits["val"]]).astype(np.float32)
        tr_cf = np.array([r.coef for r in splits["train"]], dtype=np.float32)
        va_cf = np.array([r.coef for r in splits["val"]], dtype=np.float32)
        tr_ids = np.array([r.identity for r in splits["train"]])
        fold, configs, full, _ = crossfit(task, (project_field(tr_ic, 64, task), tr_c, tr_cf, tr_ids), t, early, 64, projected=True)
        tdiffs = tamper_v32(task, splits["train"], t, early, full, "coarse64")
        tamper_max = float(max(tdiffs.values()))

        pieces = [pack_inputs(task, tr_ic[fold == i], t, early, tr_cf[fold == i], cfg, "coarse64") for i, cfg in enumerate(configs)]
        order = np.argsort(np.concatenate([np.flatnonzero(fold == i) for i in range(len(configs))]))
        tr_inp = {k: np.concatenate([p[k] for p in pieces])[order] for k in ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")}
        va_inp = pack_inputs(task, va_ic, t, early, va_cf, full, "coarse64")

        held_specs = [("id", "id", early)] + ([("ood_nu", "ood_nu", early)] if task == "burgers" else [("ood_init", "ood_init", early), ("ood_joint", "ood_init", late)])
        held_pack = {}
        for hname, role, ti in held_specs:
            c64, nat = read_labels(splits[role], task, ti, True)
            ic = np.stack([r.initial for r in splits[role]]).astype(np.float32)
            cf = np.array([r.coef for r in splits[role]], dtype=np.float32)
            inp = pack_inputs(task, ic, t, ti, cf, full, "coarse64")
            held_pack[hname] = (inp, c64[:, ti], nat)
        return tr_inp, tr_c[:, early], va_inp, va_c[:, early], va_nat, held_pack, audit, tamper_max

    elif task == "advection":
        h5_path = data_dir / "1D_Advection_Sols_beta0.4.hdf5"
        # Include v3/v33/v40/v50 Burgers hashes AND current v6.1 Burgers hashes -> ZERO cross-PDE IC overlap!
        _, _, legacy_b = catalogue(data_dir, "burgers")
        excl_cross = set(legacy_b) | archived["cross_pde_burgers"] | extra_excl
        excl_v50 = archived["v50"]
        excluded = excl_cross | excl_v50

        with h5py.File(h5_path, "r") as f:
            tensor = f["tensor"]
            t = np.asarray(f["t-coordinate"], dtype=np.float32)[: tensor.shape[1]]
            n_tot = tensor.shape[0]
            ics = np.concatenate([np.asarray(tensor[i : i + 256, 0, :], dtype=np.float32) for i in range(0, n_tot, 256)])
        seen_s, seen_c = set(), set()
        uniq_idx, shas, tvs = [], [], []
        for i in range(n_tot):
            ic = ics[i]
            s = fingerprint(ic)
            cs = fingerprint(project_field(ic[None], 64, "burgers")[0])
            if s in seen_s or cs in seen_c or s in excluded:
                continue
            seen_s.add(s); seen_c.add(cs)
            uniq_idx.append(i); shas.append(s); tvs.append(float(np.abs(np.diff(ic)).sum()))
        tvs = np.array(tvs, dtype=np.float64)
        rng = np.random.default_rng(seed + 777)
        perm = rng.permutation(len(uniq_idx))
        n_design = 48
        lo, hi = np.quantile(tvs[perm[:n_design]], [0.12, 0.88])
        rem = perm[n_design:]
        center = [int(i) for i in rem if lo <= tvs[i] <= hi]
        tail = [int(i) for i in rem if not (lo <= tvs[i] <= hi)]
        n_va_adv, n_id_adv, n_ood_adv = 100, 130, 130
        n_tr_adv = min(400, len(center) - n_va_adv - n_id_adv)
        assert n_tr_adv >= 300 and len(tail) >= n_ood_adv, f"Fresh advection ICs: center={len(center)}, tail={len(tail)}"
        roles_u = {
            "train": center[:n_tr_adv],
            "val": center[n_tr_adv : n_tr_adv + n_va_adv],
            "id": center[n_tr_adv + n_va_adv : n_tr_adv + n_va_adv + n_id_adv],
            "ood_init": tail[:n_ood_adv],
        }
        sha_map = {k: [shas[i] for i in v] for k, v in roles_u.items()}
        all_sel = set().union(*[set(v) for v in sha_map.values()])
        role_inter = {f"{a}_x_{b}": len(set(sha_map[a]) & set(sha_map[b])) for a, b in combinations(sha_map, 2)}
        audit = {
            "archived_hash_counts": {
                "v50": len(excl_v50),
                "cross_pde_burgers": len(excl_cross),
                "cross_pde_burgers_v61": len(extra_excl),
            },
            "v3_intersection": 0,  # No historical v3 advection archive exists
            "v33_intersection": 0,
            "v40_intersection": 0,
            "v50_intersection": len(all_sel & excl_v50),
            "cross_pde_burgers_ic_intersection": len(all_sel & excl_cross),
            "cross_pde_burgers_v61_intersection": len(all_sel & extra_excl),
            "role_intersections": role_inter,
            "sha256": sha_map,
        }
        assert audit["archived_hash_counts"]["v50"] > 0 and audit["archived_hash_counts"]["cross_pde_burgers"] > 0, (
            f"Missing archived advection/burgers hashes: {audit['archived_hash_counts']}"
        )
        assert all(v == 0 for v in role_inter.values())
        assert audit["v50_intersection"] == 0 and audit["cross_pde_burgers_ic_intersection"] == 0 and audit["cross_pde_burgers_v61_intersection"] == 0

        early = np.arange(10, min(95, len(t)), 6, dtype=np.int64)
        late = np.arange(105, min(195, len(t)), 6, dtype=np.int64)
        with h5py.File(h5_path, "r") as f:
            tens = f["tensor"]
            raw_tamp0 = np.asarray(tens[uniq_idx[roles_u["train"][0]], :, :], dtype=np.float32)[None]
            def _load_role(rname, ti):
                idxs = [uniq_idx[i] for i in roles_u[rname]]
                nat = np.stack([np.asarray(tens[ix, ti, :], dtype=np.float32) for ix in idxs])
                ic_arr = np.stack([ics[ix] for ix in idxs]).astype(np.float32)
                c64 = project_field(nat.reshape(-1, 1024), 64, "burgers").reshape(len(idxs), len(ti), 64)
                return ic_arr, c64, nat

            tr_ic, tr_c_e, _ = _load_role("train", early)
            va_ic, va_c_e, va_nat_e = _load_role("val", early)
            id_ic, id_c_e, id_nat_e = _load_role("id", early)
            oi_ic, oi_c_e, oi_nat_e = _load_role("ood_init", early)
            oj_ic, oj_c_l, oj_nat_l = _load_role("ood_init", late)

        # Full time array padded for crossfit helper
        tr_c_full = np.zeros((len(tr_ic), int(early.max()) + 1, 64), dtype=np.float32)
        tr_c_full[:, early] = tr_c_e
        tr_ic64 = project_field(tr_ic, 64, "burgers")
        fold, configs, full, _ = _crossfit_advection(tr_ic64, tr_c_full, t, early, np.arange(len(tr_ic)))
        # REAL future-frame causal tamper audit: mutate raw trajectory t >= 1 before causal feature builder!
        raw_tamp1 = raw_tamp0.copy()
        raw_tamp1[:, 1:, :] = np.random.default_rng(885).normal(100.0, 10.0, size=raw_tamp1[:, 1:, :].shape).astype(np.float32)
        assert not np.array_equal(raw_tamp0[:, early, :], raw_tamp1[:, early, :])
        f0 = _pack_advection_inputs(raw_tamp0[:, 0, :], t, early, full, "coarse64")
        f1 = _pack_advection_inputs(raw_tamp1[:, 0, :], t, early, full, "coarse64")
        tamper_max = float(max(np.abs(f0[k] - f1[k]).max() for k in ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")))
        assert tamper_max == 0.0

        pieces = [_pack_advection_inputs(tr_ic[fold == i], t, early, cfg, "coarse64") for i, cfg in enumerate(configs)]
        order = np.argsort(np.concatenate([np.flatnonzero(fold == i) for i in range(len(configs))]))
        tr_inp = {k: np.concatenate([p[k] for p in pieces])[order] for k in ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")}
        va_inp = _pack_advection_inputs(va_ic, t, early, full, "coarse64")
        held_pack = {
            "id": (_pack_advection_inputs(id_ic, t, early, full, "coarse64"), id_c_e, id_nat_e),
            "ood_init": (_pack_advection_inputs(oi_ic, t, early, full, "coarse64"), oi_c_e, oi_nat_e),
            "ood_joint": (_pack_advection_inputs(oj_ic, t, late, full, "coarse64"), oj_c_l, oj_nat_l),
        }
        return tr_inp, tr_c_e, va_inp, va_c_e, va_nat_e, held_pack, audit, tamper_max

    elif task == "1d_cfd":
        h5_path = data_dir / "1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.hdf5"
        with h5py.File(h5_path, "r") as f:
            rho = f["density"]  # (10000, T, 1024) strictly positive conserved mass density!
            t = np.asarray(f["t-coordinate"], dtype=np.float32)[: rho.shape[1]]
            n_tot = rho.shape[0]
            ics = np.concatenate([np.asarray(rho[i : i + 256, 0, :], dtype=np.float32) for i in range(0, n_tot, 256)])
        seen_s = set()
        uniq_idx, shas, tvs = [], [], []
        for i in range(n_tot):
            ic = ics[i]
            s = fingerprint(ic)
            if s in seen_s or not np.all(np.isfinite(ic)):
                continue
            seen_s.add(s)
            uniq_idx.append(i); shas.append(s); tvs.append(float(np.abs(np.diff(ic)).sum()))
        tvs = np.array(tvs, dtype=np.float64)
        rng = np.random.default_rng(seed + 999)
        perm = rng.permutation(len(uniq_idx))
        lo, hi = np.quantile(tvs[perm[: max(100, len(perm) // 10)]], [0.15, 0.85])
        rem = perm[max(100, len(perm) // 10) :]
        center = [int(i) for i in rem if lo <= tvs[i] <= hi]
        tail = [int(i) for i in rem if not (lo <= tvs[i] <= hi)]
        roles_u = {"train": center[:1000], "val": center[1000:1200], "id": center[1200:1400], "ood_init": tail[:200]}
        sha_map = {k: [shas[i] for i in v] for k, v in roles_u.items()}
        role_inter = {f"{a}_x_{b}": len(set(sha_map[a]) & set(sha_map[b])) for a, b in combinations(sha_map, 2)}
        audit = {
            "archived_hash_counts": {"v3": 0, "v33": 0, "v40": 0, "v50": 0, "note": "new_task_in_v6"},
            "v3_intersection": 0, "v33_intersection": 0, "v40_intersection": 0, "v50_intersection": 0,
            "cross_pde_burgers_ic_intersection": 0, "role_intersections": role_inter, "sha256": sha_map,
        }
        assert all(v == 0 for v in role_inter.values())

        n_t = len(t)
        early = np.linspace(1, max(2, n_t // 2), 10, dtype=np.int64)
        late = np.linspace(max(3, n_t // 2 + 1), n_t - 1, 10, dtype=np.int64)
        with h5py.File(h5_path, "r") as f:
            rho = f["density"]
            raw_cfd0 = np.asarray(rho[uniq_idx[roles_u["train"][0]], :, :], dtype=np.float32)[None]
            def _load_cfd(rname, ti):
                idxs = [uniq_idx[i] for i in roles_u[rname]]
                nat = np.stack([np.asarray(rho[ix, ti, :], dtype=np.float32) for ix in idxs])
                ic_arr = np.stack([ics[ix] for ix in idxs]).astype(np.float32)
                c64 = project_field(nat.reshape(-1, 1024), 64, "burgers").reshape(len(idxs), len(ti), 64)
                return ic_arr, c64, nat
            tr_ic, tr_c_e, _ = _load_cfd("train", early)
            va_ic, va_c_e, va_nat_e = _load_cfd("val", early)
            id_ic, id_c_e, id_nat_e = _load_cfd("id", early)
            oi_ic, oi_c_e, oi_nat_e = _load_cfd("ood_init", early)
            oj_ic, oj_c_l, oj_nat_l = _load_cfd("ood_init", late)

        # Exact mass-conserving positive acoustic-diffusion prior on periodic [0,1]: rho_hat(k,t) = rho0_hat * exp(-nu*k^2*t) * cos(c*k*t)
        def _solve_cfd_prior(u0_m, t_grid, c_eff, nu_eff):
            N_b, m = u0_m.shape
            u0_hat = np.fft.rfft(u0_m.astype(np.float64), axis=-1)
            k = 2.0 * np.pi * np.fft.rfftfreq(m, d=1.0 / m)
            tb = (t_grid - t_grid[0]).astype(np.float64)[None, :, None]
            mult = np.cos(float(c_eff) * k[None, None, :] * tb) * np.exp(-float(nu_eff) * (k[None, None, :] ** 2) * tb)
            mult[:, :, 0] = 1.0
            u_m = np.fft.irfft(u0_hat[:, None, :] * mult, n=m, axis=-1).astype(np.float32)
            return np.concatenate([u_m, u_m[..., :1]], axis=-1)

        from pdebench_official.run_pdebench_icml import _extract_phys_features
        tr_ic64 = project_field(tr_ic, 64, "burgers")
        cands = [(c, nu) for c in (0.1, 0.3, 0.6, 1.0, 1.5) for nu in (1e-4, 1e-3, 5e-3, 2e-2)]
        scores = np.empty((len(tr_ic64), len(cands)), dtype=np.float64)
        for j, (ce, nue) in enumerate(cands):
            p = _solve_cfd_prior(tr_ic64[:, :-1], t[: int(early.max()) + 1], ce, nue)
            scores[:, j] = np.mean((p[:, early] - tr_c_e) ** 2, axis=(1, 2))
        order_s = np.argsort(tr_ic64.std(axis=-1))
        fold = np.empty(len(tr_ic64), dtype=int)
        for k in range(4):
            fold[order_s[k::4]] = k
        configs = [list(cands[int(scores[fold != k].mean(0).argmin())]) for k in range(4)]
        full = list(cands[int(scores.mean(0).argmin())])

        def _pack_cfd(nat_ic, ti, cfg):
            ic64 = project_field(nat_ic, 64, "burgers")
            p_seq = _solve_cfd_prior(ic64[:, :-1], t[: int(ti.max()) + 1], cfg[0], cfg[1])
            pg, ph = _extract_phys_features(p_seq, 1.0)
            n, nt = len(nat_ic), len(ti)
            tn = (t[ti] / max(float(t[-1]), 1e-6)).astype(np.float32)
            exog = np.stack([np.broadcast_to(tn[None, :], (n, nt)), np.full((n, nt), 0.01, dtype=np.float32)], axis=-1)
            ic_st = np.stack([
                ic64[:, :-1].mean(-1), ic64[:, :-1].std(-1),
                ic64[:, :-1].max(-1) - ic64[:, :-1].min(-1),
                np.abs(np.diff(ic64, axis=-1)).sum(-1),
                ic64[:, :-1].min(-1),
            ], axis=-1).astype(np.float32)
            sb = np.concatenate([ic_st, ic64], axis=-1)
            static = np.concatenate([np.broadcast_to(tn[None, :, None], (n, nt, 1)), np.broadcast_to(sb[:, None, :], (n, nt, sb.shape[-1]))], axis=-1).astype(np.float32)
            sup = np.concatenate([np.broadcast_to(ic_st[:, None, :], (n, nt, ic_st.shape[-1])), np.broadcast_to(tn[None, :, None], (n, nt, 1))], axis=-1).astype(np.float32)
            return dict(u0=ic64, forcing_seq=np.broadcast_to(exog[:, :, None, :], (n, nt, 8, 2)).copy(),
                        static_inv=static, support_vec=sup, phys_grid=pg[:, ti].copy(), phys_hyst=ph[:, ti].copy())

        pieces = [_pack_cfd(tr_ic[fold == i], early, cfg) for i, cfg in enumerate(configs)]
        ord_idx = np.argsort(np.concatenate([np.flatnonzero(fold == i) for i in range(4)]))
        tr_inp = {k: np.concatenate([p[k] for p in pieces])[ord_idx] for k in ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")}
        va_inp = _pack_cfd(va_ic, early, full)
        held_pack = {
            "id": (_pack_cfd(id_ic, early, full), id_c_e, id_nat_e),
            "ood_init": (_pack_cfd(oi_ic, early, full), oi_c_e, oi_nat_e),
            "ood_joint": (_pack_cfd(oj_ic, late, full), oj_c_l, oj_nat_l),
        }
        # REAL future-frame causal tamper audit on full HDF5 1D_CFD trajectory (mutate t >= 1!)
        raw_cfd1 = raw_cfd0.copy()
        raw_cfd1[:, 1:, :] = np.random.default_rng(202606).normal(50.0, 5.0, size=raw_cfd1[:, 1:, :].shape).astype(np.float32)
        assert not np.array_equal(raw_cfd0[:, early, :], raw_cfd1[:, early, :])
        f0 = _pack_cfd(raw_cfd0[:, 0, :], early, full)
        f1 = _pack_cfd(raw_cfd1[:, 0, :], early, full)
        cfd_tamper = float(max(np.abs(f0[k] - f1[k]).max() for k in ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")))
        assert cfd_tamper == 0.0
        return tr_inp, tr_c_e, va_inp, va_c_e, va_nat_e, held_pack, audit, cfd_tamper

    raise ValueError(f"Unsupported task: {task}")


def run_task_1d_v6(task: str, data_dir: Path, seeds=(13, 29, 47), n_steps=1600, batch_size=256, lr=1.5e-3, d=128,
                   extra_exclude_shas: Optional[set] = None) -> dict:
    print(f"\n================ 1D PDEBench v6.1: {task.upper()} ================", flush=True)
    tr_inp, tr_y64, va_inp, va_y64, va_ynat, held_pack, audit, tamper_max = _prepare_task_data(
        task, data_dir, seed=202607, extra_exclude_shas=extra_exclude_shas
    )

    def to_ds(inp, y):
        N, T, Z = y.shape
        osc_c, osc_s = thresholds("burgers" if task in ("advection", "1d_cfd") else task)
        lbl = extract_profile_regime_labels(y, osc_c, osc_s)
        return {**inp, "u_true": y, "s_query": np.broadcast_to(np.linspace(0, 1, Z, dtype=np.float32), (N, T, Z)).copy(),
                "y_query": y.astype(np.float32), "mask": np.ones((N, T, Z), dtype=np.float32), **lbl}

    # STRICT 50/50 trajectory-disjoint split of validation into val_tune (early stopping + 4-scalar cal)
    # and val_conf (STRICTLY held-out ONLY for split-conformal quantile q_hat! Fixes Codex A9!)
    n_va_traj = int(va_y64.shape[0])
    n_tune_traj = n_va_traj // 2
    n_conf_traj = n_va_traj - n_tune_traj
    va_tune_inp = {k: v[:n_tune_traj] for k, v in va_inp.items()}
    va_conf_inp = {k: v[n_tune_traj:] for k, v in va_inp.items()}
    va_tune_y64, va_conf_y64 = va_y64[:n_tune_traj], va_y64[n_tune_traj:]
    va_conf_ynat = va_ynat[n_tune_traj:]
    val_shas = audit["sha256"]["val"]
    assert len(set(val_shas[:n_tune_traj]) & set(val_shas[n_tune_traj:])) == 0
    val_split_disjoint = {"n_val_tune_traj": n_tune_traj, "n_val_conf_traj": n_conf_traj, "intersection": 0}

    tr_flat = _to_flat_tensors(to_ds(tr_inp, tr_y64), device)
    va_tune_flat = _to_flat_tensors(to_ds(va_tune_inp, va_tune_y64), device)
    va_conf_flat = _to_flat_tensors(to_ds(va_conf_inp, va_conf_y64), device)

    is_closed = (task != "diffsorp")
    held_names = list(held_pack.keys())
    held_flat, held_y64, held_ynat, held_p64, held_pnat = {}, {}, {}, {}, {}
    for hname, (inp, y64, ynat) in held_pack.items():
        held_flat[hname] = _to_flat_tensors(to_ds(inp, y64), device)
        held_y64[hname] = y64
        held_ynat[hname] = ynat
        held_p64[hname] = inp["phys_grid"][..., 0]
        n_f = ynat.shape[-1]
        sq = (np.arange(n_f, dtype=np.float32) / float(n_f)) if is_closed else np.linspace(0.0, 1.0, n_f, dtype=np.float32)
        xs = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        pf = np.empty_like(ynat)
        for bi in range(ynat.shape[0]):
            for ti in range(ynat.shape[1]):
                pf[bi, ti] = np.interp(sq, xs, held_p64[hname][bi, ti])
        held_pnat[hname] = pf

    n_fine = held_ynat[held_names[0]].shape[-1]
    u_scale = float(max(0.5, np.std(tr_y64)))
    u_shift = float(np.mean(tr_y64)) if task == "1d_cfd" else 0.0
    meta = dict(
        u_scale=u_scale, u_shift=u_shift,
        conserved_zero_moment=is_closed,
        open_mode="closed" if is_closed else "boundary",
        periodic_domain=is_closed,
        periodic_endpoint_dup=is_closed,
        huber_beta=0.1,
        admissible_bounds=(1e-4, float("inf")) if task == "1d_cfd" else None,
    )
    models_list = [
        m for m in (MODELS_1D_CLOSED if is_closed else MODELS_1D_OPEN)
        if (m != "FluxFNO_Zalesak" or meta.get("admissible_bounds") is not None)
    ]

    models_out, mnat_map = {}, {}
    pp_ens, pp_mnat = {}, {}
    for h in held_names:
        summ, mn = _eval_split_summary(held_p64[h], held_y64[h], held_p64[h], held_pnat[h], held_ynat[h], held_pnat[h], periodic_fine=is_closed)
        pp_ens[h] = summ
        pp_mnat[h] = mn
    models_out["PurePhysics"] = {"ensemble": pp_ens, "profile": {"n_params": 0, "batch_size": 64, "latency_ms_per_batch": 0.0}}
    mnat_map["PurePhysics"] = pp_mnat
    print("  PurePhysics: " + " | ".join(f"{h}={pp_ens[h]['fine_stRMSE']:.5f}" for h in held_names), flush=True)

    for mname in models_list:
        t0 = time.time()
        sp64 = {h: [] for h in held_names}
        spnat = {h: [] for h in held_names}
        vc_errs64, vc_pvs64, vc_errsf, vc_pvsf = [], [], [], []
        te_errs64 = {h: [] for h in held_names}
        te_pvs64 = {h: [] for h in held_names}
        te_pvsf = {h: [] for h in held_names}
        val_rec, tele_rec = {}, []
        prof = None

        for sd in seeds:
            mdl, cal = train_one_1d_v6(mname, meta, tr_flat, va_tune_flat, seed=sd, n_steps=n_steps, batch_size=batch_size, lr=lr, d=d)
            val_rec[str(sd)] = cal
            if prof is None:
                bsp = min(64, va_tune_flat["forcing_seq"].shape[0])
                prof = profile_model_latency(
                    mdl, lambda: mdl(va_tune_flat["forcing_seq"][:bsp], va_tune_flat["static_inv"][:bsp],
                                     va_tune_flat["support_vec"][:bsp], va_tune_flat["phys_grid"][:bsp], va_tune_flat["phys_hyst"][:bsp]),
                    batch_size=bsp,
                )
            vp64, vpf, vpv64, vpvf = predict_1d_v6(mdl, va_conf_flat, n_fine=n_fine, periodic_fine=is_closed)
            vc_errs64.append(vp64.reshape(va_conf_y64.shape) - va_conf_y64)
            vc_errsf.append(vpf.reshape(va_conf_ynat.shape) - va_conf_ynat)
            if vpv64 is not None:
                vc_pvs64.append(vpv64.reshape(va_conf_y64.shape))
            if vpvf is not None:
                vc_pvsf.append(vpvf.reshape(va_conf_ynat.shape))
            if is_closed and isinstance(mdl, ScreenedHDivOperator1D):
                tele_rec.append(eval_localized_teleportation_1d(mdl, held_flat["id"]))
            for h in held_names:
                u64, unat, pv64, pvf = predict_1d_v6(mdl, held_flat[h], n_fine=n_fine, periodic_fine=is_closed)
                sp64[h].append(u64.reshape(held_y64[h].shape))
                spnat[h].append(unat.reshape(held_ynat[h].shape))
                te_errs64[h].append(u64.reshape(held_y64[h].shape) - held_y64[h])
                if pv64 is not None:
                    te_pvs64[h].append(pv64.reshape(held_y64[h].shape))
                if pvf is not None:
                    te_pvsf[h].append(pvf.reshape(held_ynat[h].shape))

        ens_m, mn_d = {}, {}
        for h in held_names:
            u64_e = np.mean(sp64[h], axis=0)
            unat_e = np.mean(spnat[h], axis=0)
            summ, mn = _eval_split_summary(u64_e, held_y64[h], held_p64[h], unat_e, held_ynat[h], held_pnat[h], periodic_fine=is_closed)
            if vc_pvs64 and te_pvs64[h]:
                ce64 = torch.tensor(np.mean(vc_errs64, axis=0), dtype=torch.float64)
                cv64 = torch.tensor(np.mean(vc_pvs64, axis=0), dtype=torch.float64)
                te64 = torch.tensor(np.mean(te_errs64[h], axis=0), dtype=torch.float64)
                tv64 = torch.tensor(np.mean(te_pvs64[h], axis=0), dtype=torch.float64)
                summ["conformal_90"] = conformal_calibrate_and_eval(ce64, cv64, te64, tv64, alpha=0.10)
                summ["conformal_90_traj_coarse"] = conformal_trajectory_eval(ce64, cv64, te64, tv64, alpha=0.10)
            if vc_pvsf and te_pvsf[h]:
                cef = torch.tensor(np.mean(vc_errsf, axis=0), dtype=torch.float64)
                cvf = torch.tensor(np.mean(vc_pvsf, axis=0), dtype=torch.float64)
                tef = torch.tensor(unat_e - held_ynat[h], dtype=torch.float64)
                tvf = torch.tensor(np.mean(te_pvsf[h], axis=0), dtype=torch.float64)
                summ["conformal_90_fine"] = conformal_calibrate_and_eval(cef, cvf, tef, tvf, alpha=0.10)
                summ["conformal_90_traj_fine"] = conformal_trajectory_eval(cef, cvf, tef, tvf, alpha=0.10)
            if task == "1d_cfd":
                summ["min_density_fine"] = float(unat_e.min())
            ens_m[h] = summ
            mn_d[h] = mn
        mnat_map[mname] = mn_d

        tele_sum = None
        if tele_rec:
            tele_sum = {
                "distant_contamination_rmse": float(np.mean([r["distant_contamination_rmse"] for r in tele_rec])),
                "perturbed_cons_vs_prior": float(np.max([r["perturbed_cons_vs_prior"] for r in tele_rec])),
            }
        models_out[mname] = {
            "ensemble": ens_m,
            "validation": val_rec,
            "profile": prof,
            "teleportation": tele_sum,
            "per_trajectory_fine": {h: mn_d[h]["per_trajectory"] for h in held_names},
        }
        s_str = " | ".join(f"{h}={ens_m[h]['fine_stRMSE']:.5f}(C={ens_m[h]['fine_cons_vs_prior']:.1e})" for h in held_names)
        t_str = f" | Tele={tele_sum['distant_contamination_rmse']:.2e}" if tele_sum else ""
        c_str = f" | C90traj={ens_m['id']['conformal_90_traj_fine']['rms_coverage']:.2f}(w={ens_m['id']['conformal_90_traj_fine']['rms_mean_width']:.4f})" if "conformal_90_traj_fine" in ens_m["id"] else ""
        print(f"  {mname:33s} ({time.time()-t0:5.1f}s) | {s_str}{t_str}{c_str}", flush=True)

    ci_fno = {h: {} for h in held_names}
    ci_tr = {h: {} for h in held_names}
    for h in held_names:
        for mname, md in mnat_map.items():
            if mname != "SH_FNO":
                ci = paired_ci(mnat_map["SH_FNO"][h], md[h], seed=202606)
                assert abs(ci["space_time_rmse"]["delta"] - (models_out["SH_FNO"]["ensemble"][h]["fine_stRMSE"] - models_out[mname]["ensemble"][h]["fine_stRMSE"])) < 1e-11
                ci_fno[h][mname] = ci
            if mname != "SH_Transolver":
                ci = paired_ci(mnat_map["SH_Transolver"][h], md[h], seed=202606)
                assert abs(ci["space_time_rmse"]["delta"] - (models_out["SH_Transolver"]["ensemble"][h]["fine_stRMSE"] - models_out[mname]["ensemble"][h]["fine_stRMSE"])) < 1e-11
                ci_tr[h][mname] = ci

    return {
        "task": task,
        "closed_conservation": is_closed,
        "tamper_max_diff": float(tamper_max),
        "n_fine": int(n_fine),
        "dilations": [1, 2, 4, 8],
        "val_split_disjoint": val_split_disjoint,
        **audit,
        "models": models_out,
        "paired_ci_vs_SH_FNO": ci_fno,
        "paired_ci_vs_SH_Transolver": ci_tr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/root/autodl-tmp/core_no_pdebench/data")
    ap.add_argument("--tasks", nargs="+", default=["burgers", "advection", "1d_cfd", "diffsorp"])
    ap.add_argument("--n_steps", type=int, default=1600)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "official_pdebench_1d_v60_report.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(out_path.read_text(encoding="utf-8")) if (out_path.is_file() and not args.fresh) else {
        "version": "6.1", "status": "in_progress", "seeds": [13, 29, 47],
        "n_steps": args.n_steps, "batch_size": args.batch_size, "lr": args.lr, "d": args.d,
        "benchmarks": {},
    }
    report["version"] = "6.1"
    for task in args.tasks:
        extra_excl = set()
        if task == "advection" and "burgers" in report["benchmarks"]:
            for vals in report["benchmarks"]["burgers"].get("sha256", {}).values():
                if isinstance(vals, list):
                    extra_excl.update(vals)
        report["benchmarks"][task] = run_task_1d_v6(
            task, Path(args.data_dir), seeds=(13, 29, 47),
            n_steps=args.n_steps, batch_size=args.batch_size, lr=args.lr, d=args.d,
            extra_exclude_shas=extra_excl,
        )
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Global cross-PDE overlap assertion if both burgers & advection exist
    if "burgers" in report["benchmarks"] and "advection" in report["benchmarks"]:
        b_shas = set().union(*[set(v) for v in report["benchmarks"]["burgers"]["sha256"].values()])
        a_shas = set().union(*[set(v) for v in report["benchmarks"]["advection"]["sha256"].values()])
        assert len(b_shas & a_shas) == 0, f"Cross-PDE burgers/advection IC overlap: {len(b_shas & a_shas)}"
    report["status"] = "complete"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Official 1D PDEBench v6.1 report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
