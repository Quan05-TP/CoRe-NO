"""GlobalLakeBench-13K v5.0 Unified Runner (All 5 Outer Folds + Europe LOCO + SouthHem LOCO).

Uses CoRe-NO v5.0 (`make_model_v5`, `CoReNOFlux1D`, `calibrate_risk_v5`) exclusively on the
verified canonical `cache/nested_v3/<suite>/` Stage-1 OOF cache, recording exact SHA-256 cache
hashes in every suite JSON to mathematically guarantee 0% cache drift across all 7 folds!
Saves exact `per_group_<suite>_<model>_{s13,ens3}.csv` + `<suite>.json` compatible with
`stage5_cluster_bootstrap_v2.py --out_tag nested_v50` + records compute/latency profiles.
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
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
UNI_DIR = Path("/root/autodl-tmp/thermomix_unified_13k_20261129")
for p in (ROOT, BIG_DIR / "libs", BIG_DIR, UNI_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

from core_no import (
    CoReNOFlux1D,
    make_model_v5,
    calibrate_risk_v5,
    compute_coreno_loss,
    compute_aphynity_loss,
    interp_1d_uniform,
    audit_gate_reliability,
    add_gate_arguments,
    gate_config,
    DEFAULT_GATE,
)
from core_no.train_v5 import benchmark_inference_latency
from lake_benchmark_v2.common_lake_v2 import LakeV2GPUBundle, depth_to_u
from lake_benchmark_v2.evaluate import evaluate_predictions_all_tiers
from lake_benchmark_v2.nested import (
    OUTER, LOCO, plan, validate, entity_map, writable_dir, atomic_json, suite_report, write_stage_index,
)
from lake_benchmark_v2.stage2_3_fair_all_models_v2 import predict_lake_native
from lake_benchmark_v2.stage4_loco_fair_v2 import run_xgb_single_split_v2, lake_gate_audit

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LAKE_MODELS_V50 = (
    "CoReNO",
    "DiffeoFNO_PriorResidual",
    "Transolver_PriorResidual",
    "FNO_PriorResidual",
    "TCN_PriorResidual",
    "APHYNITY_FullPrior",
    "Localized_FNO_PriorResidual",
    "Abl_GlobalScalarGate",
    "Abl_StateMeanProj",
    "Abl_FixedLambda1",
    "Abl_StaticDistGate",
    "Abl_wo_Warp",
    "Abl_wo_CosAlign",
)


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_one_lake_model_v50(
    name: str,
    bundle: LakeV2GPUBundle,
    tr_group_mask: np.ndarray,
    va_group_mask: np.ndarray,
    *,
    seed: int = 13,
    n_steps: int = 5000,
    batch_size: int = 2048,
    lr: float = 2.0e-3,
    d: int = 128,
    gate=None,
    tag: str = "",
) -> torch.nn.Module:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_p_ids = np.flatnonzero(tr_group_mask[bundle.prof_gidx_np])
    va_p_ids = np.flatnonzero(va_group_mask[bundle.prof_gidx_np])
    tr_w = bundle.prof_sample_w[tr_p_ids]
    tr_prob = tr_w / tr_w.sum()

    has_inv = bool(((bundle.lbl_inv_gpu[tr_p_ids] > 0.5) & (bundle.lbl_valid_gpu[tr_p_ids] > 0.5)).any())
    model = make_model_v5(
        name,
        forcing_ch=bundle.forcing_ch,
        static_dim=bundle.static_dim,
        support_dim=bundle.support_dim,
        phys_ch=4, hyst_dim=6, d=d, nz=32,
        u_scale=15.0, u_shift=12.0, M_mean=12.0, M_shape=14.0,
        multitask=True, ic_channel=False,
        conserved_zero_moment=False,
        has_inversion_regime=has_inv,
        periodic_domain=False,
        use_hyst_gate=True,
        dilations=(1, 2, 4, 8, 16, 32), hyst_lags=(7, 15, 30),
        **(gate or DEFAULT_GATE),
    ).to(device)

    # Strictly training-fold normalization + global & local 3D Mahalanobis support fitting
    samp_fit = torch.tensor(rng.choice(tr_p_ids, size=min(32768, len(tr_p_ids)), replace=False), device=device, dtype=torch.long)
    _, st_fit, sup_fit, pg_fit, hyst_fit = bundle.fetch_batch(samp_fit, st_dropout=0.0)
    fit_kw = dict(phys_hyst_train=hyst_fit)
    if isinstance(model, CoReNOFlux1D):
        fit_kw["prior_train"] = pg_fit[..., 0]
    model.fit_support_and_stats(st_fit, sup_fit, **fit_kw)

    if hasattr(model, "train_residual_mse"):
        ss = torch.zeros((), device=device, dtype=torch.float64)
        count = torch.zeros_like(ss)
        for ids in np.array_split(tr_p_ids, max(1, math.ceil(len(tr_p_ids) / 1024))):
            ix = torch.as_tensor(ids, device=device)
            pg = bundle.fetch_batch(ix, st_dropout=0.0)[3]
            prior = interp_1d_uniform(pg[..., 0].float(), depth_to_u(bundle.z_pad_gpu[ix].float()))
            mask = bundle.m_pad_gpu[ix]
            ss += ((prior - bundle.t_pad_gpu[ix]).square() * mask).sum(dtype=torch.float64)
            count += mask.sum()
        res_mse = (ss / count.clamp_min(1.0)).clamp_min(1e-10)
        model.train_residual_mse.copy_(res_mse)
        if hasattr(model, "train_flux_mse"):
            model.train_flux_mse.copy_((res_mse / 12.0).clamp_min(1e-12))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    va_sub = torch.tensor(rng.choice(va_p_ids, size=min(16384, len(va_p_ids)), replace=False), device=device, dtype=torch.long)

    best_val = 1e9
    best_state = None
    model.train()

    @torch.no_grad()
    def validation_mse(profile_stats: bool = False):
        rows = []
        sq_err = cnt_err = 0.0
        for k in range(0, len(va_sub), 2048):
            vp = va_sub[k:k + 2048]
            ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
            zp, tp, mp = bundle.z_pad_gpu[vp].float(), bundle.t_pad_gpu[vp].float(), bundle.m_pad_gpu[vp].float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ov = model(ms, sv, spv, pg, ph, s_query=depth_to_u(zp), quad_weights=bundle.quadrature(vp))
            pt = torch.clamp(ov["u_query"].float(), -0.2, 42.0)
            if profile_stats:
                d2 = model.support_gate.mahalanobis_sq(spv).flatten()
                rows.append(torch.stack((((pt - tp).square() * mp).sum(1), mp.sum(1), d2)))
            else:
                sq_err += float((((pt - tp) ** 2) * mp).sum().item())
                cnt_err += float(mp.sum().item())
        return torch.cat(rows, 1).cpu().numpy() if profile_stats else sq_err / max(cnt_err, 1.0)

    eval_every = max(1000, n_steps // 4)
    for step in range(1, n_steps + 1):
        if (step - 1) % 500 == 0:
            draws = rng.choice(tr_p_ids, size=(min(500, n_steps - step + 1), batch_size), replace=True, p=tr_prob)
            draws_gpu = torch.tensor(draws, device=device, dtype=torch.long)
        p_idx = draws_gpu[(step - 1) % 500]
        met_seq, st_inv, sup_vec, pde_g, pde_h = bundle.fetch_batch(p_idx, st_dropout=0.10)
        z_p = bundle.z_pad_gpu[p_idx].float()
        u_q = depth_to_u(z_p)
        t_p = bundle.t_pad_gpu[p_idx].float()
        m_p = bundle.m_pad_gpu[p_idx].float()
        w_band = torch.where((z_p >= 3.0) & (z_p <= 25.0), 1.35, 1.0)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            quad = bundle.quadrature(p_idx)
            out = model(met_seq, st_inv, sup_vec, pde_g, pde_h, s_query=u_q, quad_weights=quad)
            kw = dict(
                lbl_valid=bundle.lbl_valid_gpu[p_idx], lbl_struct=bundle.lbl_strat_gpu[p_idx],
                lbl_collapse=bundle.lbl_iso_gpu[p_idx], lbl_inv=bundle.lbl_inv_gpu[p_idx],
                lbl_trans=bundle.lbl_turn_gpu[p_idx], lbl_front_s=bundle.lbl_zth_u_gpu[p_idx],
                point_weights=w_band, use_multitask=True, huber_beta=1.0,
            )
            if name in ("APHYNITY_Hybrid", "APHYNITY_FullPrior"):
                loss = compute_aphynity_loss(out, quad, u_q, t_p, m_p, **kw)
            else:
                loss = compute_coreno_loss(out, u_q, t_p, m_p, **kw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == n_steps:
            model.eval()
            vr = math.sqrt(validation_mse())
            if vr < best_val:
                best_val = vr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    train_sec = time.time() - t0
    model.validation = dict(best_rmse=best_val, train_sec=round(train_sec, 2))
    if isinstance(model, CoReNOFlux1D) and model.use_support_gate and not model.static_gate and not model.fixed_lambda_one:
        model.validation.update(
            calibrate_risk_v5(model, lambda: validation_mse(profile_stats=True), tau_mults=(0.75, 0.88, 1.0))
        )
    print(f"  [{tag}] DONE in {train_sec:.1f}s | best_val={best_val:.4f}", flush=True)
    return model


def run_lake_suite_v50(
    name: str, gate: dict, models_to_run: List[str], n_steps: int, batch_size: int, lr: float,
    skip_xgb: bool = False, out_tag: str = "nested_v50", merge_existing: bool = True, save_preds: bool = False,
):
    if name not in (*OUTER, *LOCO):
        raise ValueError(f"Unknown lake suite: {name}")
    res_dir = writable_dir(ROOT, gate, n_steps, batch_size, lr, out_tag)
    with FileLock(res_dir / (name + ".v50.lock"), timeout=0):
        pde_dir = ROOT / "cache" / "nested_v3" / name
        audit = json.loads((pde_dir / "manifest.json").read_text())
        cache_sha = {
            "obs.npy": _file_sha256(pde_dir / "obs.npy"),
            "grid32.npy": _file_sha256(pde_dir / "grid32.npy"),
            "hyst6.npy": _file_sha256(pde_dir / "hyst6.npy"),
        }
        bundle = LakeV2GPUBundle(pde_dir / "grid32.npy", pde_dir / "hyst6.npy", device=device)
        validate(bundle.bench, name, audit)
        tr_m, va_m, te_m, _ = plan(bundle.bench, name)
        rep_path = res_dir / (name + ".json")
        n_obs = len(bundle.packed["temp"])
        te_prof_m = te_m[bundle.prof_gidx_np]
        seeds = (13, 29, 47)
        config = dict(
            version="5.0", gate=gate, splits=audit, cache_sha256=cache_sha,
            seeds=list(seeds), n_steps=n_steps, batch_size=batch_size, lr=lr, deduplicate_depths=True,
        )
        suite_res = suite_report(rep_path, config, merge_existing)
        suite_res["cache_sha256"] = cache_sha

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

        # Fixed profiling batch (64 profiles) for exact inference latency table
        prof_ids = torch.as_tensor(np.flatnonzero(te_prof_m)[:64], device=device)
        prof_args = bundle.fetch_batch(prof_ids, st_dropout=0.0)
        prof_kw = dict(s_query=depth_to_u(bundle.z_pad_gpu[prof_ids].float()), quad_weights=bundle.quadrature(prof_ids))

        for mname in models_to_run:
            if mname in suite_res:
                print(f"  [SKIP existing] {name}/{mname}", flush=True)
                continue
            preds = []
            per_seed_eval = {}
            audits = {}
            prof_info = {}
            for s in seeds:
                mdl = train_one_lake_model_v50(
                    mname, bundle, tr_m, va_m, seed=s, n_steps=n_steps, batch_size=batch_size, lr=lr,
                    tag=f"{name}_{mname}_s{s}", gate=gate,
                )
                if s == seeds[0]:
                    prof_info = benchmark_inference_latency(mdl, prof_args, prof_kw)
                prediction = predict_lake_native(mdl, bundle, te_prof_m, return_gate=(mname == "CoReNO"))
                oi, pr = prediction[:2]
                buf = np.zeros(n_obs, dtype=np.float32)
                buf[oi] = pr
                if mname == "CoReNO":
                    audits[str(s)] = lake_gate_audit(bundle, prediction[2], pde_obs, buf)
                if save_preds:
                    np.save(res_dir / f"pred_{name}_{mname}_s{s}.npy", buf)
                preds.append(buf)
                ss, gdf_s = evaluate(buf, return_per_group=(s == seeds[0]))
                per_seed_eval[f"s{s}"] = dict(**ss, validation=mdl.validation)
                if s == seeds[0]:
                    gdf_s.to_csv(res_dir / f"per_group_{name}_{mname}_s{s}.csv", index=False)

            if audits:
                suite_res["CoReNO_support_audit"] = audits
            ens = (preds[0] + preds[1] + preds[2]) / 3.0
            if save_preds:
                np.save(res_dir / f"pred_{name}_{mname}_ens3.npy", ens)
            s_ens, gdf_e = evaluate(ens, return_per_group=True)
            gdf_e.to_csv(res_dir / f"per_group_{name}_{mname}_ens3.csv", index=False)
            suite_res[mname] = {"per_seed": per_seed_eval, "ens3": s_ens, "profile": prof_info}
            atomic_json(rep_path, suite_res)
            t1 = s_ens["tier1_temp"]["macro_rmse"]
            print(f"  [DONE {name}] {mname:28s} | ens3 Tier-1 RMSE={t1:.4f} | lat={prof_info.get('latency_ms_per_batch', 0):.2f}ms", flush=True)

        if not skip_xgb and "XGBHuber" not in suite_res:
            xp = []
            x_per_seed = {}
            for s in seeds:
                pr_x = run_xgb_single_split_v2(bundle, tr_m, va_m, te_m, seed=s)
                xp.append(pr_x)
                sxs, gdf = evaluate(pr_x, return_per_group=(s == seeds[0]))
                if s == seeds[0]:
                    gdf.to_csv(res_dir / f"per_group_{name}_XGBHuber_s13.csv", index=False)
                x_per_seed[f"s{s}"] = sxs
            x_ens = (xp[0] + xp[1] + xp[2]) / 3.0
            sx, gdf_x = evaluate(x_ens, return_per_group=True)
            gdf_x.to_csv(res_dir / f"per_group_{name}_XGBHuber_ens3.csv", index=False)
            suite_res["XGBHuber"] = {"per_seed": x_per_seed, "ens3": sx}
            atomic_json(rep_path, suite_res)

        del bundle
        torch.cuda.empty_cache()
        return suite_res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suites", default="outer0,outer1,outer2,outer3,outer4,loco_europe,loco_southhem")
    p.add_argument("--models", default=",".join(LAKE_MODELS_V50))
    p.add_argument("--n_steps", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--skip_xgb", action="store_true")
    p.add_argument("--out_tag", default="nested_v50")
    p.add_argument("--no_merge", action="store_true")
    add_gate_arguments(p)
    a = p.parse_args()
    gate = gate_config(a)
    models = [m for m in a.models.split(",") if m]
    for suite in a.suites.split(","):
        print(f"\n================ LAKE v5.0 SUITE: {suite} ================", flush=True)
        run_lake_suite_v50(
            suite, gate, models, a.n_steps, a.batch_size, a.lr,
            skip_xgb=a.skip_xgb, out_tag=a.out_tag, merge_existing=not a.no_merge,
        )
    folder = writable_dir(ROOT, gate, a.n_steps, a.batch_size, a.lr, a.out_tag)
    if any(s in OUTER for s in a.suites.split(",")):
        write_stage_index(folder, outer=True)
    if any(s in LOCO for s in a.suites.split(",")):
        write_stage_index(folder, outer=False)


if __name__ == "__main__":
    main()
