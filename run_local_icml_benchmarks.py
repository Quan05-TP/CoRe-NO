"""Local three-PDE comparison with matched seeds, sparse queries and training budgets."""
from __future__ import annotations
import argparse
import zlib
import hashlib
import shutil
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from benchmarks.common_bench import make_sparse_queries
from core_no import DEFAULT_GATE, add_gate_arguments, gate_config, compute_probconserv_loss, compute_aphynity_loss
from core_no import calibrate_risk, interp_1d_uniform, make_model, compute_coreno_loss, compute_pgnn_loss
from benchmarks import (
    build_benchmark1_convdiff,
    build_benchmark2_stefan,
    build_benchmark3_burgers,
    evaluate_pde_predictions,
    paired_bootstrap_systems,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FULL_PRIOR_CONTROLS = ["Localized_FNO_PriorResidual","APHYNITY_FullPrior","ProbConserv_FullPriorLearnedMean"]

ALL_MODELS = [
    "CoReNO", "FNO_PriorResidual", "TCN_PriorResidual", "APHYNITY_Hybrid",
    "DeepONet_PriorResidual", "ProbConserv_LearnedMean", "Abl_StaticDistGate", "CoReNO_v2_StaticGate",
    "Operator_ProbConserv", "Localized_FNO", "FNO1D", "TCN_MultiTask", "DeepONet",
    "Abl_wo_SupportGate", "Abl_wo_HystGate", "Abl_wo_Warp", "Abl_wo_Proto",
    "Abl_wo_Physics", "Abl_wo_OrthoProj", *FULL_PRIOR_CONTROLS,
]
MULTITASK_MODELS = set(ALL_MODELS) | {"Transolver_PriorResidual", "Abl_wo_Action", "Abl_FixedLambda1", "FNO_PriorResidual_FineGrid", "CoReNO_v3", "Abl_wo_JSGate", "Abl_wo_DiffeoHead", "PGNN_PhysLoss", "PatchTST",
    "DeepONet_PriorResidual", "Mamba_MultiTask", "ProbConserv_LearnedMean", "APHYNITY_SnapshotResidual"}


def _to_flat_tensors(split_dict: dict, dev: torch.device) -> Dict[str, torch.Tensor]:
    N, Te = split_dict["u_true"].shape[:2]
    M = N * Te
    return {
        "forcing_seq": torch.tensor(split_dict["forcing_seq"].reshape(M, *split_dict["forcing_seq"].shape[2:]), device=dev, dtype=torch.float32),
        "static_inv": torch.tensor(split_dict["static_inv"].reshape(M, -1), device=dev, dtype=torch.float32),
        "support_vec": torch.tensor(split_dict["support_vec"].reshape(M, -1), device=dev, dtype=torch.float32),
        "phys_grid": torch.tensor(split_dict["phys_grid"].reshape(M, *split_dict["phys_grid"].shape[2:]), device=dev, dtype=torch.float32),
        "phys_hyst": torch.tensor(split_dict["phys_hyst"].reshape(M, -1), device=dev, dtype=torch.float32),
        "u_true": torch.tensor(split_dict["u_true"].reshape(M, -1), device=dev, dtype=torch.float32),
        "s_query": torch.tensor(split_dict["s_query"].reshape(M, -1), device=dev, dtype=torch.float32),
        "y_query": torch.tensor(split_dict["y_query"].reshape(M, -1), device=dev, dtype=torch.float32),
        "mask": torch.tensor(split_dict["mask"].reshape(M, -1), device=dev, dtype=torch.float32),
        "is_struct": torch.tensor(split_dict["is_struct"].reshape(M), device=dev, dtype=torch.float32),
        "is_collapse": torch.tensor(split_dict["is_collapse"].reshape(M), device=dev, dtype=torch.float32),
        "is_inv": torch.tensor(split_dict["is_inv"].reshape(M), device=dev, dtype=torch.float32),
        "is_trans": torch.tensor(split_dict["is_trans"].reshape(M), device=dev, dtype=torch.float32),
        "front_s": torch.tensor(split_dict["front_s"].reshape(M), device=dev, dtype=torch.float32),
    }


@torch.no_grad()
def predict_split_dense(model: torch.nn.Module, flat: Dict[str, torch.Tensor], shape_NT: Tuple[int, int], batch_size: int = 512) -> np.ndarray:
    model.eval()
    M = flat["forcing_seq"].shape[0]
    preds = []
    for k in range(0, M, batch_size):
        sl = slice(k, k + batch_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                flat["forcing_seq"][sl],
                flat["static_inv"][sl],
                flat["support_vec"][sl],
                flat["phys_grid"][sl],
                flat["phys_hyst"][sl],
                s_query=None,
            )
        preds.append(out["u_grid"].float().cpu().numpy())
    arr = np.concatenate(preds, axis=0)
    return arr.reshape(shape_NT[0], shape_NT[1], -1)


def train_one_model(
    name: str,
    meta: dict,
    tr_flat: Dict[str, torch.Tensor],
    va_flat: Dict[str, torch.Tensor],
    seed: int,
    n_steps: int = 900,
    batch_size: int = 128,
    lr: float = 1.5e-3,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = make_model(
        name,
        forcing_ch=meta["forcing_ch"],
        static_dim=meta["static_dim"],
        support_dim=meta["support_dim"],
        phys_ch=meta["phys_ch"],
        hyst_dim=meta["hyst_dim"],
        d=meta.get("width",96),
        conserved_zero_moment=meta.get("conserved_zero_moment",False),
        has_inversion_regime=meta.get("has_inversion_regime",False),
        nz=meta["nz"],
        u_scale=meta["u_scale"],
        u_shift=meta["u_shift"],
        M_mean=meta["M_mean"],
        M_shape=meta["M_shape"],
        seq_len=meta["seq_len"],
        dilations=meta["dilations"],
        hyst_lags=meta["hyst_lags"],
        projection_fp32=meta.get("projection_fp32", False),
        ic_channel=meta.get("ic_channel", False),
        **meta.get("gate", DEFAULT_GATE),
    ).to(device)
    model.fit_support_and_stats(tr_flat["static_inv"], tr_flat["support_vec"], phys_hyst_train=tr_flat["phys_hyst"])

    if hasattr(model, "fit_residual_scale"):
        prior_q = (interp_1d_uniform(tr_flat["phys_grid"][...,0],tr_flat["s_query"]) if model.use_physics
                   else torch.full_like(tr_flat["y_query"],model.u_shift))
        model.fit_residual_scale(prior_q,tr_flat["y_query"],tr_flat["mask"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    M_tr = tr_flat["forcing_seq"].shape[0]
    M_va = va_flat["forcing_seq"].shape[0]
    use_mt = name in MULTITASK_MODELS and not meta.get("field_only", False)
    huber_beta = 0.5 if meta["u_scale"] <= 5.0 else 1.0

    best_val = 1e9
    best_state = None
    model.train()

    @torch.no_grad()
    def validation_mse(profile_stats=False):
        rows = []
        sq_err = 0.0
        tot = 0
        with torch.no_grad():
            for k in range(0, M_va, 512):
                sl = slice(k, k + 512)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ov = model(
                        va_flat["forcing_seq"][sl], va_flat["static_inv"][sl],
                        va_flat["support_vec"][sl], va_flat["phys_grid"][sl],
                        va_flat["phys_hyst"][sl], s_query=va_flat["s_query"][sl],
                    )
                diff = ov["u_query"].float() - va_flat["y_query"][sl]
                mask = va_flat["mask"][sl]
                if profile_stats:
                    d2 = model.support_gate.mahalanobis_sq(va_flat["support_vec"][sl]).flatten()
                    rows.append(torch.stack(((diff.square()*mask).sum(1), mask.sum(1), d2)))
                    continue
                sq_err += float((diff.square()*mask).sum())
                tot += float(mask.sum())
        return torch.cat(rows, 1).cpu().numpy() if profile_stats else sq_err / max(tot,1)

    for step in range(1, n_steps + 1):
        idx = torch.tensor(rng.integers(0, M_tr, size=batch_size), device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                tr_flat["forcing_seq"][idx],
                tr_flat["static_inv"][idx],
                tr_flat["support_vec"][idx],
                tr_flat["phys_grid"][idx],
                tr_flat["phys_hyst"][idx],
                s_query=tr_flat["s_query"][idx],
            )
            args = (tr_flat["s_query"][idx], tr_flat["y_query"][idx], tr_flat["mask"][idx])
            kw = dict(lbl_struct=tr_flat["is_struct"][idx], lbl_collapse=tr_flat["is_collapse"][idx],
                      lbl_inv=tr_flat["is_inv"][idx], lbl_trans=tr_flat["is_trans"][idx],
                      lbl_front_s=tr_flat["front_s"][idx], use_multitask=use_mt, huber_beta=huber_beta)
            if name == "PGNN_PhysLoss":
                loss = compute_pgnn_loss(out, tr_flat["phys_grid"][idx], model.w_quad, *args, **kw)
            elif name in ("Operator_ProbConserv", "ProbConserv_LearnedMean","ProbConserv_FullPriorLearnedMean"):
                loss = compute_probconserv_loss(out, *args, **kw)
            elif name in ("APHYNITY_Hybrid", "APHYNITY_SnapshotResidual","APHYNITY_FullPrior"):
                loss = compute_aphynity_loss(out, model.w_quad, *args, **kw)
            else:
                loss = compute_coreno_loss(out, *args, **kw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % min(150,max(1,n_steps//4)) == 0 or step == n_steps:
            model.eval()
            val_rmse = math.sqrt(validation_mse())
            if val_rmse < best_val:
                best_val = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    model.validation = dict(best_rmse=best_val,selection="masked query RMSE")
    if hasattr(model, "hyst_norm") and model.use_hyst_gate:
        model.validation["a_floor"] = float(model.gate_floor_raw.detach().sigmoid())
    if hasattr(model, "lambda_act"):
        model.validation.update(lambda_act=model.lambda_act, fixed_lambda_one=model.fixed_lambda_one)
    if hasattr(model, "fit_epistemic_baseline") and model.use_support_gate and not model.static_gate and not model.fixed_lambda_one:
        with torch.no_grad():
            n_eb = min(4096, M_tr)
            eb_idx = torch.tensor(rng.choice(M_tr, size=n_eb, replace=False), device=device, dtype=torch.long)
            v_chunks = []
            for k in range(0, n_eb, 512):
                sl = eb_idx[k:k+512]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ov_tr = model(tr_flat["forcing_seq"][sl], tr_flat["static_inv"][sl], tr_flat["support_vec"][sl],
                                  tr_flat["phys_grid"][sl], tr_flat["phys_hyst"][sl])
                v_chunks.append(ov_tr["v_epist"].float())
            model.fit_epistemic_baseline(torch.cat(v_chunks))
            model.validation["train_epist_median"] = float(model.train_epist_median.item())
    if hasattr(model,"risk_coefficients") and model.use_support_gate and not model.static_gate and not model.fixed_lambda_one:
        if meta.get("calibrate_gate",True):
            vf_grid = (0.0, 0.5, 1.0) if meta.get("use_var_floor_grid", False) else (0.0,)
            model.validation.update(calibrate_risk(model, lambda: validation_mse(profile_stats=True), var_floor_mults=vf_grid))
        else:
            gamma = model.risk_coefficients.tolist()
            model.validation.update(method="fixed a priori",gamma_before=gamma,gamma_after=gamma,
                                    validation_mse_before=best_val**2,validation_mse_after=best_val**2)
    return model


def _agg_seed_dicts(seed_dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = list(seed_dicts[0].keys())
    out = {}
    for k in keys:
        vals = [d[k] for d in seed_dicts if not math.isnan(d[k])]
        if vals:
            out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)}
        else:
            out[k] = {"mean": float("nan"), "std": float("nan")}
    return out


def _load_or_build_benchmark(bench_name: str, builder_fn) -> dict:
    cdir = ROOT / "cache" / "v3"
    cdir.mkdir(parents=True, exist_ok=True)
    cp = cdir / f"{bench_name}.pt"
    legacy = ROOT/"cache"/cp.name
    if not cp.exists() and legacy.exists():
        shutil.copyfile(legacy,cp)
    if cp.exists():
        print(f"  [CACHE HIT] Loaded {cp.name}", flush=True)
        ds = torch.load(cp, weights_only=False)
        # Preserve the cached trajectories and OOF solver, regenerate every query.
        seed = {"Bench1_ForcedConvDiff": 101, "Bench2_TwoPhaseStefan": 202,
                "Bench3_ForcedBurgers": 303}[bench_name]
        for key in ("train", "val", "test_id", "test_ood"):
            d = ds[key]
            noise = (0.03 if seed == 303 else 0.05) if key == "train" else 0.0
            d["s_query"], d["y_query"], d["mask"] = make_sparse_queries(
                d["u_true"], d["s_query"].shape[-1], seed+zlib.crc32(key.encode()), noise)
        return ds
    ds = builder_fn(device=device)
    torch.save(ds, cp)
    return ds


def run_benchmark(bench_name: str, builder_fn, seeds=(13, 29, 47), n_steps: int = 1000, gate=None, progress=None, previous=None, model_names=None) -> dict:
    model_names = ALL_MODELS if model_names is None else model_names
    t_b = time.time()
    print(f"\n====================================================================", flush=True)
    print(f"=== RUNNING BENCHMARK: {bench_name} (3 SEEDS x {n_steps} STEPS) ===", flush=True)
    print(f"====================================================================", flush=True)
    ds = _load_or_build_benchmark(bench_name, builder_fn)
    meta = ds["meta"]
    meta["has_inversion_regime"] = bool(ds["train"]["is_inv"].any())
    meta["calibrate_gate"] = n_steps >= 150
    meta["conserved_zero_moment"] = False  # Local Burgers is forced with a source.
    meta["data_sha256"] = digest(ROOT/"cache"/"v3"/(bench_name+".pt"))
    meta["gate"] = dict(gate or DEFAULT_GATE)
    stefan = bench_name == "Bench2_TwoPhaseStefan"

    tr_flat = _to_flat_tensors(ds["train"], device)
    va_flat = _to_flat_tensors(ds["val"], device)
    id_flat = _to_flat_tensors(ds["test_id"], device)
    ood_flat = _to_flat_tensors(ds["test_ood"], device)

    u_id_true = ds["test_id"]["u_true"]
    u_ood_true = ds["test_ood"]["u_true"]
    osc_c, osc_s, inv_c = meta["osc_collapse_thr"], meta["osc_struct_thr"], meta["inv_check"]

    def evaluate(pred, truth, *args, **kwargs):
        if stefan:
            split = ds["test_id"] if truth is u_id_true else ds["test_ood"]
            st = split["static_inv"][:,0]
            kwargs.update(latent_heat=5*st[:,3],slab_length=np.exp(st[:,0])-.2)
        return evaluate_pde_predictions(pred,truth,*args,**kwargs)

    results = {"meta": meta, "models": {}, "bootstrap_vs_CoReNO_ens3": {}, "bootstrap_vs_CoReNO_s13": {}}

    if previous:
        results["models"].update(previous["models"])
        if "CoReNO_mean_lambda" in previous:
            results["CoReNO_mean_lambda"] = previous["CoReNO_mean_lambda"]
        results["system_rmse"] = previous.get("system_rmse",{}).copy()
    else:
        results["system_rmse"] = {}

    # 0. Pure Cross-Fitted Coarse Physics Prior
    u_id_phys = ds["test_id"]["phys_grid"][:, :, :, 0]
    u_ood_phys = ds["test_ood"]["phys_grid"][:, :, :, 0]
    m_id_p, ps_id_p = evaluate(u_id_phys, u_id_true, osc_c, osc_s, inv_c, stefan=stefan)
    m_ood_p, ps_ood_p = evaluate(u_ood_phys, u_ood_true, osc_c, osc_s, inv_c, stefan=stefan)
    results["models"]["PurePhysics"] = {"id_ens3": m_id_p, "ood_ens3": m_ood_p, "id_single_mean_std": _agg_seed_dicts([m_id_p]), "ood_single_mean_std": _agg_seed_dicts([m_ood_p])}
    per_sys_id_ens = {"PurePhysics": ps_id_p}
    per_sys_ood_ens = {"PurePhysics": ps_ood_p}
    per_sys_id_s13 = {"PurePhysics": ps_id_p}
    per_sys_ood_s13 = {"PurePhysics": ps_ood_p}
    print(f"  {'PurePhysics':20s} | ID RMSE={m_id_p['rmse']:.4f} Front={m_id_p['front_mae']:.4f} ColF1={m_id_p['collapse_F1']:.3f} EvF1={m_id_p['event_F1']:.3f} | OOD RMSE={m_ood_p['rmse']:.4f} Front={m_ood_p['front_mae']:.4f} ColF1={m_ood_p['collapse_F1']:.3f}", flush=True)

    if progress:
        progress(results)

    # 1. All neural models across identical 3 seeds!
    for mname in model_names:
        saved = results["system_rmse"].get(mname)
        if saved is not None:
            for dest,key in ((per_sys_id_ens,"id_ensemble"),(per_sys_ood_ens,"ood_ensemble"),
                             (per_sys_id_s13,"id_single"),(per_sys_ood_s13,"ood_single")):
                dest[mname] = np.asarray(saved[key])
            continue
        t_m = time.time()
        id_preds, ood_preds = [], []
        id_seed_m, ood_seed_m = [], []
        validation = {}
        for s in seeds:
            mdl = train_one_model(mname, meta, tr_flat, va_flat, seed=s, n_steps=n_steps)
            validation[str(s)] = mdl.validation
            p_id = predict_split_dense(mdl, id_flat, u_id_true.shape[:2])
            p_ood = predict_split_dense(mdl, ood_flat, u_ood_true.shape[:2])
            id_preds.append(p_id); ood_preds.append(p_ood)
            mi, psi = evaluate(p_id, u_id_true, osc_c, osc_s, inv_c, stefan=stefan)
            mo, pso = evaluate(p_ood, u_ood_true, osc_c, osc_s, inv_c, stefan=stefan)
            id_seed_m.append(mi); ood_seed_m.append(mo)
            if s == seeds[0]:
                per_sys_id_s13[mname] = psi
                per_sys_ood_s13[mname] = pso
            if mname == "CoReNO" and s == seeds[0]:
                with torch.no_grad():
                    def actual_gate(flat):
                        values = []
                        for k in range(0,len(flat["support_vec"]),256):
                            inputs = [flat[key][k:k+256] for key in ("forcing_seq","static_inv","support_vec","phys_grid","phys_hyst")]
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type=="cuda"):
                                values.append(mdl(*inputs)["lambda_sup"])
                        return float(torch.cat(values).mean())
                    results["CoReNO_mean_lambda"] = {"id": actual_gate(id_flat), "ood": actual_gate(ood_flat)}

            print(f"    {mname} seed {s} trained and evaluated", flush=True)

        p_id_ens = np.mean(id_preds, axis=0)
        p_ood_ens = np.mean(ood_preds, axis=0)
        mi_e, psi_e = evaluate(p_id_ens, u_id_true, osc_c, osc_s, inv_c, stefan=stefan)
        mo_e, pso_e = evaluate(p_ood_ens, u_ood_true, osc_c, osc_s, inv_c, stefan=stefan)
        per_sys_id_ens[mname] = psi_e
        per_sys_ood_ens[mname] = pso_e
        id_ms = _agg_seed_dicts(id_seed_m)
        ood_ms = _agg_seed_dicts(ood_seed_m)
        results["models"][mname] = {
            "id_single_mean_std": id_ms,
            "ood_single_mean_std": ood_ms,
            "id_ens3": mi_e,
            "ood_ens3": mo_e,
            "parameters": sum(p.numel() for p in mdl.parameters()),
            "elapsed_sec": time.time()-t_m, "validation":validation,
            "per_seed":{str(seed):dict(id=a,ood=b) for seed,a,b in zip(seeds,id_seed_m,ood_seed_m)},
        }
        results["system_rmse"][mname] = dict(id_ensemble=psi_e.tolist(),ood_ensemble=pso_e.tolist(),
            id_single=per_sys_id_s13[mname].tolist(),ood_single=per_sys_ood_s13[mname].tolist())
        if progress:
            progress(results)
        print(
            f"  {mname:20s} ({time.time()-t_m:4.1f}s) | "
            f"ID 1s={id_ms['rmse']['mean']:.4f}±{id_ms['rmse']['std']:.4f} (ens={mi_e['rmse']:.4f}) Front={mi_e['front_mae']:.4f} ColF1={mi_e['collapse_F1']:.3f} EvF1={mi_e['event_F1']:.3f} | "
            f"OOD 1s={ood_ms['rmse']['mean']:.4f}±{ood_ms['rmse']['std']:.4f} (ens={mo_e['rmse']:.4f}) Front={mo_e['front_mae']:.4f} ColF1={mo_e['collapse_F1']:.3f}",
            flush=True,
        )

    # 2. System-level paired bootstrap (BOTH 3-seed ens vs 3-seed ens AND single-seed s13 vs s13!)
    comparisons = ["PurePhysics",*(m for m in model_names if m!="CoReNO")] if "CoReNO" in per_sys_id_ens else []
    for mname in comparisons:
        results["bootstrap_vs_CoReNO_ens3"][mname] = {
            "id_rmse": paired_bootstrap_systems(per_sys_id_ens["CoReNO"], per_sys_id_ens[mname]),
            "ood_rmse": paired_bootstrap_systems(per_sys_ood_ens["CoReNO"], per_sys_ood_ens[mname]),
        }
        results["bootstrap_vs_CoReNO_s13"][mname] = {
            "id_rmse": paired_bootstrap_systems(per_sys_id_s13["CoReNO"], per_sys_id_s13[mname]),
            "ood_rmse": paired_bootstrap_systems(per_sys_ood_s13["CoReNO"], per_sys_ood_s13[mname]),
        }

    results["elapsed_min"] = round((time.time() - t_b) / 60.0, 2)
    return results


def digest(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def source_digests():
    paths = [Path(__file__),*sorted((ROOT/"core_no").glob("*.py")),*sorted((ROOT/"benchmarks").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def main():
    t0 = time.time()
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    add_gate_arguments(parser)
    parser.add_argument("--resume",action="store_true",help="Continue completed v3 benchmarks and saved paired-system rows")
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, help="Train only these models in a separate report")
    parser.add_argument("--output",type=Path,help="Write the training batch to this JSON path")
    parser.add_argument("--quick",action="store_true",help="128 updates, same width, batch and three seeds, principal comparisons")
    parser.add_argument("--full_prior_controls_only",action="store_true",help="Evaluate three additional information-matched controls")
    args = parser.parse_args()
    steps = 128 if args.quick else args.steps
    models = (["CoReNO","CoReNO_v2_StaticGate","FNO_PriorResidual","DeepONet_PriorResidual","APHYNITY_Hybrid",
               "Abl_StaticDistGate","Abl_wo_SupportGate","Abl_wo_OrthoProj","TCN_PriorResidual",
               "ProbConserv_LearnedMean","Localized_FNO"] if args.quick else ALL_MODELS)
    if args.full_prior_controls_only:
        models = FULL_PRIOR_CONTROLS
    if args.models:
        models = args.models
    gate = gate_config(args)
    all_out = {"status": "in_progress", "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
               "gate": gate, "seeds": [13,29,47], "steps": steps,"protocol":"v3","model_aliases":{"Abl_wo_JSGate":"Abl_wo_SupportGate","CoReNO_v3":"CoReNO"}, "models":models,"batch_size":128,"width":96,"lr":.0015,
               "source_sha256":source_digests(), "torch_version":torch.__version__,"cuda_version":torch.version.cuda, "benchmarks": {}}
    out_p = res_dir / ("local_3benchmarks_quick_v3_report.json" if args.quick else "local_3benchmarks_v3_report.json")
    if args.full_prior_controls_only:
        out_p = res_dir/"local_3benchmarks_full_prior_v3_report.json"
    if args.models:
        out_p = res_dir/"local_3benchmarks_subset_v31_report.json"
    if args.output:
        out_p = args.output
    previous_seconds = 0.
    if args.resume and out_p.exists():
        prior = json.loads(out_p.read_text())
        if any(prior[k]!=all_out[k] for k in ("gate","seeds","steps","device","source_sha256","models")):
            raise ValueError("Resume configuration differs from existing report")
        previous_seconds = prior["total_elapsed_sec"]
        all_out["benchmarks"] = prior["benchmarks"]
        for name,row in all_out["benchmarks"].items():
            if row["meta"]["data_sha256"]!=digest(ROOT/"cache"/"v3"/(name+".pt")):
                raise ValueError(f"Changed benchmark cache for {name}")
    def save():
        all_out["total_elapsed_sec"] = previous_seconds + time.time()-t0
        temp = out_p.with_suffix(".tmp")
        temp.write_text(json.dumps(json.loads(json.dumps(all_out), parse_constant=lambda _: None), indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(out_p)

    for bname, bfn in [
        ("Bench1_ForcedConvDiff", build_benchmark1_convdiff),
        ("Bench2_TwoPhaseStefan", build_benchmark2_stefan),
        ("Bench3_ForcedBurgers", build_benchmark3_burgers),
    ]:
        previous = all_out["benchmarks"].get(bname,{})
        if args.resume and "elapsed_min" in previous and set(models)<=previous["models"].keys():
            continue
        def progress(partial):
            all_out["benchmarks"][bname] = partial
            save()
        res = run_benchmark(bname, bfn, n_steps=steps, gate=gate, progress=progress,previous=previous,model_names=models)
        progress(res)
    all_out["total_elapsed_sec"] = time.time()-t0
    all_out["total_elapsed_min"] = round((previous_seconds + time.time() - t0) / 60.0, 2)
    all_out["status"] = "complete"
    save()
    print(f"\n=== ALL 3 GENERAL PDE BENCHMARKS COMPLETE in {all_out['total_elapsed_min']} min -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
