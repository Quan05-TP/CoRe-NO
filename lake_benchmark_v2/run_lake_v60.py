"""GlobalLakeBench-13K v6.0 Unified Runner (Screened H(div)-Wiener Operators: SH-FNO & SH-Transolver).

Runs ALL 5 outer spatial folds (outer0..outer4) + continent-out LOCO (loco_europe, loco_southhem)
on the canonical `cache/nested_v3/<suite>/` Stage-1 OOF cache, recording exact SHA-256 hashes of
ALL FOUR cache files (`obs.npy`, `classical_obs.npy`, `grid32.npy`, `hyst6.npy`) to eliminate
cross-host cache drift (resolving Codex A12!).

Saves exact `per_group_<suite>_<model>_{s13,ens3}.csv` + `<suite>.json` compatible with
`stage5_cluster_bootstrap_v2.py --out_tag nested_v60` + 90% split-conformal coverage/width
+ synchronized perf_counter latency profiles with exact recorded batch_size!
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
UNI_DIR = Path("/root/autodl-tmp/thermomix_unified_13k_20261129")
for p in (ROOT, BIG_DIR / "libs", BIG_DIR, UNI_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from filelock import FileLock

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

from core_no import (
    compute_coreno_loss,
    compute_aphynity_loss,
    interp_1d_uniform,
    add_gate_arguments,
    gate_config,
    DEFAULT_GATE,
)
from core_no.hdiv_wiener import conformal_calibrate_and_eval
from core_no.models_v6 import ScreenedHDivOperator1D
from core_no.train_v6 import make_model_v6, profile_model_latency
from lake_benchmark_v2.common_lake_v2 import LakeV2GPUBundle, depth_to_u
from lake_benchmark_v2.evaluate import evaluate_predictions_all_tiers
from lake_benchmark_v2.nested import (
    OUTER, LOCO, plan, validate, writable_dir, atomic_json, suite_report, write_stage_index,
)
from lake_benchmark_v2.stage4_loco_fair_v2 import run_xgb_single_split_v2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LAKE_MODELS_V60 = (
    "SH_FNO",
    "SH_Transolver",
    "Abl_PriorProbConserv",
    "Abl_PureHMinus1",
    "Abl_HomogeneousMob",
    "Abl_EpistemicOnly",
    "FNO_PriorResidual",
    "Transolver_PriorResidual",
    "DiffeoFNO_PriorResidual",
    "Localized_FNO_PriorResidual",
    "APHYNITY_FullPrior",
    "TCN_PriorResidual",
)


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lake_shno_loss(out, u_q, t_p, m_p, w_band, *, lbl_valid, lbl_struct, lbl_collapse, lbl_inv, lbl_trans, huber_beta=1.0):
    u_pred = out["u_query"]
    wt = m_p * w_band
    denom = wt.sum().clamp_min(1.0)
    loss = (F.smooth_l1_loss(u_pred, t_p, beta=huber_beta, reduction="none") * wt).sum() / denom

    if "r_heads" in out:
        prior_q = interp_1d_uniform(out["prior"], u_q)
        rh = out["r_heads"]
        B, M, Nz = rh.shape
        rh_q = interp_1d_uniform(
            rh.reshape(B * M, Nz), u_q.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)
        ).reshape(B, M, -1)
        y_h = prior_q.unsqueeze(1) + rh_q
        l_h = (F.smooth_l1_loss(y_h, t_p.unsqueeze(1).expand_as(y_h), beta=huber_beta, reduction="none") * wt.unsqueeze(1)).sum() / (denom * M)
        loss = loss + 0.25 * l_h

    if "v_ale" in out:
        r_q = out["u_query"].detach()
        v_q = interp_1d_uniform(out["v_ale"], u_q).clamp_min(1e-4)
        err2 = (r_q - t_p).square()
        nll = 0.5 * (torch.log(v_q) + err2 / v_q) * (v_q.detach() ** 0.5)
        loss = loss + 0.05 * ((nll * wt).sum() / denom)

    # Equal multi-task regime auxiliary loss (identical to all lake baselines!)
    if "struct_logit" in out:
        lv = lbl_valid.float()
        if lv.sum() > 0:
            l_reg = (
                F.binary_cross_entropy_with_logits(out["struct_logit"], lbl_struct.float(), reduction="none")
                + F.binary_cross_entropy_with_logits(out["collapse_logit"], lbl_collapse.float(), reduction="none")
                + F.binary_cross_entropy_with_logits(out["inv_logit"], lbl_inv.float(), reduction="none")
                + F.binary_cross_entropy_with_logits(out["trans_logit"], lbl_trans.float(), reduction="none")
            )
            loss = loss + 0.15 * ((l_reg * lv).sum() / lv.sum().clamp_min(1.0))
    return loss


@torch.no_grad()
def _calibrate_lake_v6(model: ScreenedHDivOperator1D, bundle: LakeV2GPUBundle, va_ids: torch.Tensor, tail_weight: float = 0.20) -> dict:
    model.eval()
    if model.operator_mode in ("unconstrained", "meanproj"):
        return {}
    cached, all_d = [], []
    for k in range(0, len(va_ids), 2048):
        vp = va_ids[k : k + 2048]
        ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
        zp, tp, mp = bundle.z_pad_gpu[vp].float(), bundle.t_pad_gpu[vp].float(), bundle.m_pad_gpu[vp].float()
        uq = depth_to_u(zp)
        B = ms.shape[0]
        w_use = model._default_weights(B, model.nz, device, ms.dtype)
        c_now = model.tcn(ms)[:, :, -1]
        s_emb = model.static_enc(sv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        coords = model.s_grid.to(device=device, dtype=ms.dtype).unsqueeze(0).expand(B, -1)
        prior = pg[..., 0]
        h = model._encode_backbone(ctx, coords, pg, ph, None)
        rm = model.res_main(h).squeeze(-1) * model.u_scale
        _, ve = model._compute_epistemic_probes(h, training=False)
        va = (F.softplus(model.logvar_head(h).squeeze(-1)) + 1e-3) * model.v_prior.to(ms.dtype)
        eg = model.global_meter.excess(spv)
        all_d.append(eg.cpu())
        cached.append((prior, rm, ve, va, h, coords, spv, w_use, uq, tp, mp, eg))

    d_cat = torch.cat(all_d)
    k_t = max(1, int(round(d_cat.numel() * 0.80)))
    t_thr = float(torch.kthvalue(d_cat, min(d_cat.numel(), k_t)).values.item())

    def eval_cfg(tv, to, gm, gd):
        model.tau_var.fill_(tv); model.tau_ood.fill_(to)
        model.gamma_mob.fill_(gm); model.gamma_du.fill_(gd)
        sq_a = cnt_a = sq_t = cnt_t = 0.0
        for prior, rm, ve, va, h, coords, spv, w_use, uq, tp, mp, eg in cached:
            ug, _, _, _ = model._apply_hdiv_operator(prior, rm, ve, va, h, coords, spv, w_use, return_post_diag=False)
            pt = torch.clamp(interp_1d_uniform(ug, uq), -0.2, 42.0)
            se = (pt - tp).square() * mp
            sq_a += float(se.sum().item()); cnt_a += float(mp.sum().item())
            mt = eg >= t_thr
            if mt.any():
                sq_t += float(se[mt].sum().item()); cnt_t += float(mp[mt].sum().item())
        vm = sq_a / max(cnt_a, 1.0)
        tm = sq_t / max(cnt_t, 1.0) if cnt_t > 0 else vm
        return (1.0 - tail_weight) * vm + tail_weight * tm, math.sqrt(vm), math.sqrt(tm)

    tv_g = (0.01, 0.05, 0.2, 0.8, 3.0)
    to_g = (0.0,) if model.operator_mode == "epistemic_only" else (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0)
    gm_g = (1.0,) if model.operator_mode == "prior_probconserv" else (0.1, 0.3, 0.7, 1.5, 3.0)
    gd_g = (1.0,) if model.operator_mode == "pure_hminus1" else (0.25, 0.7, 1.5, 4.0)

    init_to = 0.0 if model.operator_mode == "epistemic_only" else 0.08
    if model.operator_mode == "epistemic_only":
        model.tau_ood.fill_(0.0)
    best = (1e18, 0.08, init_to, 1.0, 1.0, 0.0, 0.0)
    for _ in range(2):
        _, tv_b, to_b, gm_b, gd_b, _, _ = best
        for tv in tv_g:
            for to in to_g:
                obj, vr, tr = eval_cfg(tv, to, gm_b, gd_b)
                if obj < best[0]:
                    best = (obj, tv, to, gm_b, gd_b, vr, tr)
        _, tv_b, to_b, gm_b, gd_b, _, _ = best
        for gm in gm_g:
            for gd in gd_g:
                obj, vr, tr = eval_cfg(tv_b, to_b, gm, gd)
                if obj < best[0]:
                    best = (obj, tv_b, to_b, gm, gd, vr, tr)
    _, tv, to, gm, gd, vr, tr = best
    model.tau_var.fill_(tv); model.tau_ood.fill_(to)
    model.gamma_mob.fill_(gm); model.gamma_du.fill_(gd)
    return dict(tau_var=tv, tau_ood=to, gamma_mob=gm, gamma_du=gd, val_rmse=vr, tail_rmse=tr)


@torch.no_grad()
def predict_lake_v6_with_var(model, bundle: LakeV2GPUBundle, prof_mask_np: np.ndarray, n_obs: int, batch_size: int = 2048):
    """Evaluates EVERY native observed depth (5.62M points, exact ragged grouping) + optional posterior variance."""
    model.eval()
    buf = np.zeros(n_obs, dtype=np.float32)
    is_sh = isinstance(model, ScreenedHDivOperator1D)
    var_buf = np.zeros(n_obs, dtype=np.float32) if is_sh else None
    p_ids = np.flatnonzero(prof_mask_np)
    starts = bundle.packed["prof_starts"].numpy()
    ends = bundle.packed["prof_ends"].numpy()
    z_all = bundle.packed["depth"].numpy()
    lengths = ends[p_ids] - starts[p_ids]
    for count in np.unique(lengths):
        ids = p_ids[lengths == count]
        block = max(1, min(batch_size, 65536 // max(int(count), 1)))
        for k in range(0, len(ids), block):
            rows = ids[k : k + block]
            sub = torch.as_tensor(rows, device=device, dtype=torch.long)
            idx = starts[rows, None] + np.arange(int(count))
            coords = depth_to_u(torch.as_tensor(z_all[idx], device=device, dtype=torch.float32))
            ms, sv, spv, pg, ph = bundle.fetch_batch(sub, st_dropout=0.0)
            kw = {"return_post_diag": True} if is_sh else {}
            ov = model(ms, sv, spv, pg, ph, s_query=coords, quad_weights=bundle.quadrature(sub), **kw)
            pt = torch.clamp(ov["u_query"].float(), -0.2, 42.0).cpu().numpy()
            buf[idx.reshape(-1)] = pt.reshape(-1)
            if is_sh and "post_var_query" in ov:
                pv = ov["post_var_query"].float().cpu().numpy()
                var_buf[idx.reshape(-1)] = pv.reshape(-1)
    return buf, var_buf


def train_one_lake_model_v60(
    name: str, bundle: LakeV2GPUBundle, tr_group_mask: np.ndarray, va_group_mask: np.ndarray,
    *, seed: int = 13, n_steps: int = 5000, batch_size: int = 2048, lr: float = 2.0e-3, d: int = 128, tag: str = "",
):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_p_ids = np.flatnonzero(tr_group_mask[bundle.prof_gidx_np])
    va_p_ids = np.flatnonzero(va_group_mask[bundle.prof_gidx_np])
    tr_w = bundle.prof_sample_w[tr_p_ids]
    tr_prob = tr_w / tr_w.sum()

    model = make_model_v6(
        name,
        forcing_ch=bundle.forcing_ch, static_dim=bundle.static_dim, support_dim=bundle.support_dim,
        phys_ch=4, hyst_dim=6, d=d, nz=32, u_scale=15.0, u_shift=12.0,
        multitask=True, ic_channel=False, conserved_zero_moment=False, open_mode="boundary",
        periodic_domain=False, dilations=(1, 2, 4, 8, 16, 32),
    ).to(device)

    samp_fit = torch.tensor(rng.choice(tr_p_ids, size=min(32768, len(tr_p_ids)), replace=False), device=device, dtype=torch.long)
    _, st_fit, sup_fit, pg_fit, _ = bundle.fetch_batch(samp_fit, st_dropout=0.0)
    if hasattr(model, "fit_support_and_stats"):
        if isinstance(model, ScreenedHDivOperator1D):
            model.fit_support_and_stats(st_fit, sup_fit, phys_train=pg_fit)
            # Compute exact training empirical-Bayes prior variance v_prior on observed lake depths!
            with torch.no_grad():
                ss = cnt = 0.0
                for k in range(0, len(samp_fit), 2048):
                    ix = samp_fit[k : k + 2048]
                    pg = bundle.fetch_batch(ix, st_dropout=0.0)[3]
                    pr = interp_1d_uniform(pg[..., 0].float(), depth_to_u(bundle.z_pad_gpu[ix].float()))
                    mp = bundle.m_pad_gpu[ix].float()
                    ss += float(((pr - bundle.t_pad_gpu[ix].float()).square() * mp).sum().item())
                    cnt += float(mp.sum().item())
                model.v_prior.fill_(max(1e-4, ss / max(cnt, 1.0)))
            model.tau_var.fill_(0.05)
            model.tau_ood.fill_(0.0 if model.operator_mode == "epistemic_only" else 0.05)
        else:
            model.fit_support_and_stats(st_fit, sup_fit)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    va_sub = torch.tensor(rng.choice(va_p_ids, size=min(16384, len(va_p_ids)), replace=False), device=device, dtype=torch.long)
    best_val, best_state = 1e9, None

    @torch.no_grad()
    def val_rmse():
        model.eval()
        sq = cnt = 0.0
        for k in range(0, len(va_sub), 2048):
            vp = va_sub[k : k + 2048]
            ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
            zp, tp, mp = bundle.z_pad_gpu[vp].float(), bundle.t_pad_gpu[vp].float(), bundle.m_pad_gpu[vp].float()
            ov = model(ms, sv, spv, pg, ph, s_query=depth_to_u(zp), quad_weights=bundle.quadrature(vp))
            pt = torch.clamp(ov["u_query"].float(), -0.2, 42.0)
            sq += float(((pt - tp).square() * mp).sum().item())
            cnt += float(mp.sum().item())
        return math.sqrt(sq / max(cnt, 1.0))

    eval_every = max(1000, n_steps // 4)
    for step in range(1, n_steps + 1):
        if (step - 1) % 500 == 0:
            draws = rng.choice(tr_p_ids, size=(min(500, n_steps - step + 1), batch_size), replace=True, p=tr_prob)
            draws_gpu = torch.tensor(draws, device=device, dtype=torch.long)
        p_idx = draws_gpu[(step - 1) % 500]
        ms, sv, spv, pg, ph = bundle.fetch_batch(p_idx, st_dropout=0.10)
        zp, tp, mp = bundle.z_pad_gpu[p_idx].float(), bundle.t_pad_gpu[p_idx].float(), bundle.m_pad_gpu[p_idx].float()
        uq = depth_to_u(zp)
        w_band = torch.where((zp >= 3.0) & (zp <= 25.0), 1.35, 1.0)
        quad = bundle.quadrature(p_idx)

        opt.zero_grad(set_to_none=True)
        model.train()
        out = model(ms, sv, spv, pg, ph, s_query=uq, quad_weights=quad)
        if isinstance(model, ScreenedHDivOperator1D):
            loss = _lake_shno_loss(
                out, uq, tp, mp, w_band,
                lbl_valid=bundle.lbl_valid_gpu[p_idx], lbl_struct=bundle.lbl_strat_gpu[p_idx],
                lbl_collapse=bundle.lbl_iso_gpu[p_idx], lbl_inv=bundle.lbl_inv_gpu[p_idx],
                lbl_trans=bundle.lbl_turn_gpu[p_idx], huber_beta=1.0,
            )
        else:
            kw = dict(
                lbl_valid=bundle.lbl_valid_gpu[p_idx], lbl_struct=bundle.lbl_strat_gpu[p_idx],
                lbl_collapse=bundle.lbl_iso_gpu[p_idx], lbl_inv=bundle.lbl_inv_gpu[p_idx],
                lbl_trans=bundle.lbl_turn_gpu[p_idx], lbl_front_s=bundle.lbl_zth_u_gpu[p_idx],
                point_weights=w_band, use_multitask=True, huber_beta=1.0,
            )
            loss = compute_aphynity_loss(out, quad, uq, tp, mp, **kw) if name == "APHYNITY_FullPrior" else compute_coreno_loss(out, uq, tp, mp, **kw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == n_steps:
            vr = val_rmse()
            if vr < best_val:
                best_val = vr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    train_sec = time.time() - t0
    cal = _calibrate_lake_v6(model, bundle, va_sub) if isinstance(model, ScreenedHDivOperator1D) else {}
    cal["best_val_rmse"] = best_val
    cal["train_sec"] = round(train_sec, 2)
    print(f"  [{tag}] DONE in {train_sec:.1f}s | best_val={best_val:.4f} | cal={cal}", flush=True)
    return model, cal


def run_lake_suite_v60(name: str, gate: dict, models_to_run: List[str], n_steps: int, batch_size: int, lr: float,
                       skip_xgb: bool = False, out_tag: str = "nested_v60", merge_existing: bool = True):
    res_dir = writable_dir(ROOT, gate, n_steps, batch_size, lr, out_tag)
    with FileLock(res_dir / (name + ".v60.lock"), timeout=0):
        pde_dir = ROOT / "cache" / "nested_v3" / name
        audit = json.loads((pde_dir / "manifest.json").read_text())
        # Hash ALL FOUR canonical cache files (resolving Codex A12!)
        cache_sha = {
            "obs.npy": _file_sha256(pde_dir / "obs.npy"),
            "classical_obs.npy": _file_sha256(pde_dir / "classical_obs.npy"),
            "grid32.npy": _file_sha256(pde_dir / "grid32.npy"),
            "hyst6.npy": _file_sha256(pde_dir / "hyst6.npy"),
        }
        bundle = LakeV2GPUBundle(pde_dir / "grid32.npy", pde_dir / "hyst6.npy", device=device)
        validate(bundle.bench, name, audit)
        tr_m, va_m, te_m, _ = plan(bundle.bench, name)
        # STRICT 50/50 group-disjoint split of validation into va_tune_m (early stopping + 4-scalar cal)
        # and va_conf_m (STRICTLY held-out ONLY for split-conformal quantile q_hat! Fixes Codex A9!)
        va_g_ids = np.flatnonzero(va_m)
        va_tune_m = np.zeros_like(va_m)
        va_conf_m = np.zeros_like(va_m)
        va_tune_m[va_g_ids[0::2]] = True
        va_conf_m[va_g_ids[1::2]] = True
        assert not np.any(va_tune_m & va_conf_m) and np.array_equal(va_tune_m | va_conf_m, va_m)
        val_split_disjoint = {
            "n_val_tune_groups": int(va_tune_m.sum()),
            "n_val_conf_groups": int(va_conf_m.sum()),
            "intersection": 0,
        }
        rep_path = res_dir / (name + ".json")
        n_obs = len(bundle.packed["temp"])
        te_prof_m = te_m[bundle.prof_gidx_np]
        va_tune_prof_m = va_tune_m[bundle.prof_gidx_np]
        va_conf_prof_m = va_conf_m[bundle.prof_gidx_np]
        seeds = (13, 29, 47)
        config = dict(
            version="6.1", gate=gate, splits=audit, cache_sha256=cache_sha,
            val_split_disjoint=val_split_disjoint,
            seeds=list(seeds), n_steps=n_steps, batch_size=batch_size, lr=lr, deduplicate_depths=True,
        )
        suite_res = suite_report(rep_path, config, merge_existing)
        suite_res["version"] = "6.1"
        suite_res["cache_sha256"] = cache_sha
        suite_res["val_split_disjoint"] = val_split_disjoint

        def evaluate(buf, return_per_group=True):
            return evaluate_predictions_all_tiers(
                buf, bundle.packed, bundle.bench, bundle.g_to_idx, te_m,
                return_per_group=return_per_group, deduplicate_depths=True,
            )

        pde_obs = np.load(pde_dir / "obs.npy", mmap_mode="r")
        for baseline in ("PurePhysics", "Classical_1D_PDE"):
            if baseline not in suite_res:
                prior = pde_obs if baseline == "PurePhysics" else np.load(pde_dir / "classical_obs.npy", mmap_mode="r")
                suite_res[baseline], groups = evaluate(prior)
                groups.to_csv(res_dir / f"per_group_{name}_{baseline}.csv", index=False)
                atomic_json(rep_path, suite_res)

        # Build exact val_conf & test observation masks + per-group observation index maps for exact lake-group split-conformal!
        starts_np = bundle.packed["prof_starts"].numpy()
        ends_np = bundle.packed["prof_ends"].numpy()
        va_conf_obs_mask = np.zeros(n_obs, dtype=bool)
        va_conf_by_g = {}
        for pi in np.flatnonzero(va_conf_prof_m):
            g = int(bundle.prof_gidx_np[pi])
            s0, s1 = int(starts_np[pi]), int(ends_np[pi])
            va_conf_obs_mask[s0:s1] = True
            va_conf_by_g.setdefault(g, []).append((s0, s1))
        te_obs_mask = np.zeros(n_obs, dtype=bool)
        te_by_g = {}
        for pi in np.flatnonzero(te_prof_m):
            g = int(bundle.prof_gidx_np[pi])
            s0, s1 = int(starts_np[pi]), int(ends_np[pi])
            te_obs_mask[s0:s1] = True
            te_by_g.setdefault(g, []).append((s0, s1))
        y_all = bundle.packed["temp"].numpy().astype(np.float64)

        def _group_conformal_eval(pred_va, var_va, pred_te, var_te, alpha=0.10, eps=1e-8):
            cal_s = []
            for g, spans in sorted(va_conf_by_g.items()):
                se, sv, cnt = 0.0, 0.0, 0
                for s0, s1 in spans:
                    e = pred_va[s0:s1].astype(np.float64) - y_all[s0:s1]
                    v = np.maximum(var_va[s0:s1].astype(np.float64), 0.0) + eps
                    se += float(np.sum(e * e)); sv += float(np.sum(v)); cnt += (s1 - s0)
                if cnt > 0:
                    cal_s.append(math.sqrt(se / cnt) / max(math.sqrt(sv / cnt), 1e-12))
            n_g = len(cal_s)
            k_raw = int(math.ceil((n_g + 1) * (1.0 - alpha)))
            if n_g == 0 or k_raw > n_g:
                return {"alpha": alpha, "target_coverage": 1.0 - alpha, "n_cal_groups": n_g, "valid": False,
                        "q_hat": None, "empirical_coverage": None, "mean_width": None}
            cal_s.sort()
            q_g = float(cal_s[k_raw - 1])
            cov_list, w_list = [], []
            for g, spans in sorted(te_by_g.items()):
                se, sv, cnt = 0.0, 0.0, 0
                for s0, s1 in spans:
                    e = pred_te[s0:s1].astype(np.float64) - y_all[s0:s1]
                    v = np.maximum(var_te[s0:s1].astype(np.float64), 0.0) + eps
                    se += float(np.sum(e * e)); sv += float(np.sum(v)); cnt += (s1 - s0)
                if cnt > 0:
                    rms_e = math.sqrt(se / cnt)
                    rms_s = max(math.sqrt(sv / cnt), 1e-12)
                    cov_list.append(1.0 if rms_e <= q_g * rms_s else 0.0)
                    w_list.append(2.0 * q_g * rms_s)
            return {
                "alpha": float(alpha), "target_coverage": float(1.0 - alpha),
                "n_cal_groups": int(n_g), "n_eval_groups": int(len(cov_list)), "valid": True,
                "q_hat": q_g,
                "empirical_coverage": float(np.mean(cov_list)) if cov_list else None,
                "mean_width": float(np.mean(w_list)) if w_list else None,
            }

        for mname in models_to_run:
            if mname in suite_res and merge_existing:
                print(f"  [SKIP existing] {name}/{mname}", flush=True)
                continue
            print(f"\n--- {name} | {mname} ---", flush=True)
            per_seed = {}
            ens_te_preds, ens_va_preds = [], []
            ens_te_vars, ens_va_vars = [], []
            prof = None
            for sd in seeds:
                mdl, cal = train_one_lake_model_v60(
                    mname, bundle, tr_m, va_tune_m, seed=sd, n_steps=n_steps, batch_size=batch_size, lr=lr, tag=f"{name}/{mname}/s{sd}"
                )
                if prof is None:
                    ix_p = torch.as_tensor(np.flatnonzero(va_tune_prof_m)[:64], device=device, dtype=torch.long)
                    ms_p, sv_p, spv_p, pg_p, ph_p = bundle.fetch_batch(ix_p, st_dropout=0.0)
                    uq_p = depth_to_u(bundle.z_pad_gpu[ix_p].float())
                    q_p = bundle.quadrature(ix_p)
                    prof = profile_model_latency(
                        mdl, lambda: mdl(ms_p, sv_p, spv_p, pg_p, ph_p, s_query=uq_p, quad_weights=q_p), batch_size=len(ix_p)
                    )
                te_buf, te_var = predict_lake_v6_with_var(mdl, bundle, te_prof_m, n_obs)
                ens_te_preds.append(te_buf)
                if te_var is not None:
                    va_buf, va_var = predict_lake_v6_with_var(mdl, bundle, va_conf_prof_m, n_obs)
                    ens_va_preds.append(va_buf)
                    ens_va_vars.append(va_var)
                    ens_te_vars.append(te_var)
                res_s, g_s = evaluate(te_buf, return_per_group=(sd == 13))
                if sd == 13:
                    g_s.to_csv(res_dir / f"per_group_{name}_{mname}_s13.csv", index=False)
                per_seed[f"s{sd}"] = {"metrics": res_s, "calibration": cal}

            ens_buf = np.mean(ens_te_preds, axis=0).astype(np.float32)
            res_ens, g_ens = evaluate(ens_buf, return_per_group=True)
            g_ens.to_csv(res_dir / f"per_group_{name}_{mname}_ens3.csv", index=False)
            conf90, conf90_group = None, None
            if ens_va_vars and ens_te_vars:
                va_p_mean = np.mean(ens_va_preds, axis=0)
                va_v_mean = np.mean(ens_va_vars, axis=0)
                te_v_mean = np.mean(ens_te_vars, axis=0)
                va_err = torch.tensor(va_p_mean[va_conf_obs_mask] - y_all[va_conf_obs_mask], dtype=torch.float64)
                va_v = torch.tensor(va_v_mean[va_conf_obs_mask], dtype=torch.float64)
                te_err = torch.tensor(ens_buf[te_obs_mask] - y_all[te_obs_mask], dtype=torch.float64)
                te_v = torch.tensor(te_v_mean[te_obs_mask], dtype=torch.float64)
                conf90 = conformal_calibrate_and_eval(va_err, va_v, te_err, te_v, alpha=0.10)
                conf90_group = _group_conformal_eval(va_p_mean, va_v_mean, ens_buf, te_v_mean, alpha=0.10)
            suite_res[mname] = {
                "per_seed": per_seed, "ens3": res_ens, "profile": prof,
                "conformal_90": conf90, "conformal_90_group": conf90_group,
            }
            atomic_json(rep_path, suite_res)
            t1 = res_ens["tier1_temp"]["macro_rmse"]
            al = res_ens["all_eval_groups"]["macro_rmse"]
            c_s = f" | Conf90(pw={conf90['empirical_coverage']:.3f},w={conf90['mean_width']:.2f}C; grp={conf90_group['empirical_coverage']:.3f},w={conf90_group['mean_width']:.2f}C)" if (conf90 and conf90_group and conf90_group.get("valid")) else ""
            print(f"  [ENS3] {name}/{mname}: Tier1={t1:.4f} C | All={al:.4f} C{c_s}", flush=True)

        if not skip_xgb and "XGBHuber" not in suite_res:
            print(f"\n--- {name} | XGBHuber ---", flush=True)
            xgb_ps, xgb_preds = {}, []
            for sd in seeds:
                xp = run_xgb_single_split_v2(bundle, tr_m, va_m, te_m, seed=sd)
                xgb_preds.append(xp)
                rs, gs = evaluate(xp, return_per_group=(sd == 13))
                if sd == 13:
                    gs.to_csv(res_dir / f"per_group_{name}_XGBHuber_s13.csv", index=False)
                xgb_ps[f"s{sd}"] = {"metrics": rs}
            x_ens = np.mean(xgb_preds, axis=0).astype(np.float32)
            r_xens, g_xens = evaluate(x_ens, return_per_group=True)
            g_xens.to_csv(res_dir / f"per_group_{name}_XGBHuber_ens3.csv", index=False)
            suite_res["XGBHuber"] = {"per_seed": xgb_ps, "ens3": r_xens}
            atomic_json(rep_path, suite_res)
            print(f"  [ENS3] {name}/XGBHuber: Tier1={r_xens['tier1_temp']['macro_rmse']:.4f} C | All={r_xens['all_eval_groups']['macro_rmse']:.4f} C", flush=True)

        write_stage_index(res_dir, outer=(name in OUTER))
        print(f"[SUITE COMPLETE] {name} -> {rep_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=list(LAKE_MODELS_V60))
    ap.add_argument("--n_steps", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--out_tag", default="nested_v60")
    ap.add_argument("--skip_xgb", action="store_true")
    add_gate_arguments(ap)
    args = ap.parse_args()
    gate = gate_config(args)
    for s in args.suites:
        run_lake_suite_v60(s, gate, args.models, args.n_steps, args.batch_size, args.lr,
                           skip_xgb=args.skip_xgb, out_tag=args.out_tag, merge_existing=True)


if __name__ == "__main__":
    main()
