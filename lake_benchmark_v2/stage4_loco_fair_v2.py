"""Train on nested OOF lake priors and evaluate each held-out region."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
UNI_DIR = Path("/root/autodl-tmp/thermomix_unified_13k_20261129")
V2_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BIG_DIR / "libs"))
sys.path.insert(0, str(BIG_DIR))
sys.path.insert(0, str(UNI_DIR / "scripts"))

import pandas as pd

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

from lake_benchmark_v2.evaluate import evaluate_predictions_all_tiers
from lake_benchmark_v2.nested import plan, validate, LOCO, result_dir
from core_no import add_gate_arguments, gate_config
from lake_benchmark_v2.common_lake_v2 import LakeV2GPUBundle
from lake_benchmark_v2.stage2_3_fair_all_models_v2 import (
    train_one_lake_model, predict_lake_native, build_invariant_xgb_features,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOCO_MODELS = [
    "Localized_FNO_PriorResidual","APHYNITY_FullPrior","ProbConserv_FullPriorLearnedMean",
    "CoReNO", "FNO_PriorResidual", "TCN_PriorResidual", "Abl_wo_HystGate",
    "Abl_wo_Warp", "Abl_wo_Proto", "Abl_wo_OrthoProj", "Localized_FNO", "APHYNITY_Hybrid", "Abl_StaticDistGate", "ProbConserv_LearnedMean", "Operator_ProbConserv",
    "Abl_wo_SupportGate",
    "Abl_wo_Physics",
    "TCN_MultiTask",
    "Mamba_MultiTask",
    "DeepONet", "DeepONet_PriorResidual",
    "FNO1D",
    "PatchTST",
    "PGNN_PhysLoss",
]


def run_xgb_single_split_v2(bundle: LakeV2GPUBundle, tr_m: np.ndarray, va_m: np.ndarray, te_m: np.ndarray, seed: int = 13):
    import xgboost as xgb
    y_all = bundle.packed["temp"].numpy().astype(np.float32)
    starts = bundle.packed["prof_starts"].numpy()
    ends = bundle.packed["prof_ends"].numpy()
    p_gidx = bundle.prof_gidx_np

    def obs_for_gm(gm):
        p_ids = np.flatnonzero(gm[p_gidx])
        lens = ends[p_ids] - starts[p_ids]
        out = np.empty(int(lens.sum()), dtype=np.int64)
        cur = 0
        for p in p_ids:
            lo, hi = starts[p], ends[p]
            n = hi - lo
            out[cur:cur + n] = np.arange(lo, hi, dtype=np.int64)
            cur += n
        return out

    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = obs_for_gm(tr_m), obs_for_gm(va_m), obs_for_gm(te_m)
    if len(tr_idx) > 750_000:
        tr_idx = rng.choice(tr_idx, size=750_000, replace=False)
    if len(va_idx) > 180_000:
        va_idx = rng.choice(va_idx, size=180_000, replace=False)
    dtr = xgb.DMatrix(build_invariant_xgb_features(bundle, tr_idx), label=y_all[tr_idx])
    dva = xgb.DMatrix(build_invariant_xgb_features(bundle, va_idx), label=y_all[va_idx])
    params = {
        "objective": "reg:pseudohubererror", "huber_slope": 3.5, "eval_metric": "rmse",
        "base_score": float(np.mean(y_all[tr_idx])), "tree_method": "hist", "device": "cuda",
        "max_depth": 8, "eta": 0.045, "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 5.0, "seed": seed,
    }
    bst = xgb.train(params, dtr, num_boost_round=850, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
    pred = np.zeros(len(y_all), dtype=np.float32)
    for k in range(0, len(te_idx), 400_000):
        sub_i = te_idx[k:k + 400_000]
        pred[sub_i] = np.clip(bst.predict(xgb.DMatrix(build_invariant_xgb_features(bundle, sub_i)), iteration_range=(0, bst.best_iteration + 1)).astype(np.float32), -0.2, 42.0)
    return pred


def run_suite_v2(
    name, gate, models_to_run=LOCO_MODELS, n_steps=5000, batch_size=2048, lr=2e-3, skip_xgb=False,
):
    pde_dir = V2_DIR/"cache"/"nested_v3"/name
    audit = json.loads((pde_dir/"manifest.json").read_text())
    res_dir = result_dir(V2_DIR,gate,n_steps,batch_size,lr)
    res_dir.mkdir(parents=True,exist_ok=True)
    bundle = LakeV2GPUBundle(pde_dir/"grid32.npy",pde_dir/"hyst6.npy",device=device)
    validate(bundle.bench,name,audit)
    tr_m,va_m,te_m,_ = plan(bundle.bench,name)
    rep_path = res_dir/(name+".json")
    n_obs = len(bundle.packed["temp"])
    tr_prof_m = tr_m[bundle.prof_gidx_np]
    te_prof_m = te_m[bundle.prof_gidx_np]
    seeds = (13, 29, 47)
    suite_res = {"gate":gate,"splits":audit,"seeds":list(seeds),"n_steps":n_steps,"batch_size":batch_size,"lr":lr}

    # Pure PDE-v5
    pde_obs = np.load(pde_dir / "obs.npy")
    s_pde, gdf_p = evaluate_predictions_all_tiers(pde_obs, bundle.packed, bundle.bench, bundle.g_to_idx, te_m, return_per_group=True)
    gdf_p.to_csv(res_dir / f"per_group_{name}_PurePhysics.csv", index=False)
    suite_res["PurePhysics"] = s_pde

    for mname in models_to_run:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        preds = []
        per_seed_eval = {}
        lam_tr_list, lam_te_list, dM2_te_list, dMrad_te_list = [], [], [], []
        for s in seeds:
            pred_p = res_dir / f"pred_{name}_{mname}_s{s}.npy"
            mdl = train_one_lake_model(
                mname, bundle, tr_m, va_m, seed=s,
                n_steps=n_steps, batch_size=batch_size, lr=lr,
                tag=f"{name}_{mname}_s{s}", gate=gate,
            )
            if mname == "CoReNO":
                p_tr = torch.tensor(np.flatnonzero(tr_prof_m)[:16384], device=device, dtype=torch.long)
                p_te = torch.tensor(np.flatnonzero(te_prof_m)[:16384], device=device, dtype=torch.long)
                with torch.no_grad():
                    def probe(ids):
                        lam, radius2 = [], []
                        for chunk in ids.split(256):
                            inputs = bundle.fetch_batch(chunk,st_dropout=0.)
                            out = mdl(*inputs,quad_weights=bundle.quadrature(chunk))
                            lam.append(out["lambda_sup"])
                            radius2.append(mdl.support_gate.mahalanobis_sq(inputs[2]))
                        return torch.cat(lam),torch.cat(radius2)
                    lt,_ = probe(p_tr)
                    le,dM2 = probe(p_te)
                    lam_tr_list.append(float(lt.mean()))
                    lam_te_list.append(float(le.mean()))
                    dM2_te_list.append(float(dM2.mean().item()))
                    dMrad_te_list.append(float(dM2.clamp_min(0.0).sqrt().mean().item()))
            oi, pr = predict_lake_native(mdl, bundle, te_prof_m)
            buf = np.zeros(n_obs, dtype=np.float32); buf[oi] = pr
            np.save(pred_p, buf)
            preds.append(buf)
            ss, gdf_s = evaluate_predictions_all_tiers(buf, bundle.packed, bundle.bench, bundle.g_to_idx, te_m, return_per_group=(s == seeds[0]))
            per_seed_eval[f"s{s}"] = dict(**ss,validation=mdl.validation)
            if s == seeds[0]:
                gdf_s.to_csv(res_dir / f"per_group_{name}_{mname}_s{s}.csv", index=False)

        if lam_te_list:
            suite_res["CoReNO_support_audit"] = {
                "train_mean_lambda": round(float(np.mean(lam_tr_list)), 4),
                "test_mean_lambda": round(float(np.mean(lam_te_list)), 4),
                "test_mean_dM2": round(float(np.mean(dM2_te_list)), 3),
                "test_mean_dM_radius": round(float(np.mean(dMrad_te_list)), 3),
            }

        ens = (preds[0] + preds[1] + preds[2]) / 3.0
        np.save(res_dir / f"pred_{name}_{mname}_ens3.npy", ens)
        s_ens, gdf_e = evaluate_predictions_all_tiers(ens, bundle.packed, bundle.bench, bundle.g_to_idx, te_m, return_per_group=True)
        gdf_e.to_csv(res_dir / f"per_group_{name}_{mname}_ens3.csv", index=False)
        suite_res[mname] = {"per_seed": per_seed_eval, "ens3": s_ens}
        rep_path.write_text(json.dumps(suite_res, indent=2))

    # 3-seed Symmetry-Invariant XGBoost-Huber
    if not skip_xgb:
        xp = []
        x_per_seed = {}
        for s in seeds:
            xp_p = res_dir / f"pred_{name}_XGBHuber_s{s}.npy"
            pr_x = run_xgb_single_split_v2(bundle,tr_m,va_m,te_m,seed=s)
            np.save(xp_p,pr_x)
            xp.append(pr_x)
            sxs, gdf = evaluate_predictions_all_tiers(pr_x, bundle.packed, bundle.bench, bundle.g_to_idx, te_m, return_per_group=(s==seeds[0]))
            if s==seeds[0]:
                gdf.to_csv(res_dir/f"per_group_{name}_XGBHuber_s13.csv",index=False)
            x_per_seed[f"s{s}"] = sxs
        x_ens = (xp[0] + xp[1] + xp[2]) / 3.0
        np.save(res_dir / f"pred_{name}_XGBHuber_ens3.npy", x_ens)
        sx, gdf_x = evaluate_predictions_all_tiers(x_ens, bundle.packed, bundle.bench, bundle.g_to_idx, te_m, return_per_group=True)
        gdf_x.to_csv(res_dir / f"per_group_{name}_XGBHuber_ens3.csv", index=False)
        suite_res["XGBHuber"] = {"per_seed": x_per_seed, "ens3": sx}
        rep_path.write_text(json.dumps(suite_res, indent=2))

    del bundle
    torch.cuda.empty_cache()
    return suite_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity_grouped",action="store_true",default=True,help="Physical entity isolation (always enabled in nested_v3)")
    parser.add_argument("--n_steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--suites", type=str, default="loco_europe,loco_southhem,compat_1125")
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--skip_xgb", action="store_true")
    add_gate_arguments(parser)
    args = parser.parse_args()
    gate = gate_config(args)
    reports = {}
    for name in args.suites.split(","):
        if name not in LOCO:
            raise ValueError(name)
        reports[name] = run_suite_v2(name,gate,args.models.split(",") if args.models else LOCO_MODELS,
                                     args.n_steps,args.batch_size,args.lr,args.skip_xgb)
    folder = result_dir(V2_DIR,gate,args.n_steps,args.batch_size,args.lr)
    (folder/"stage4_loco_fair_v3_report.json").write_text(json.dumps(reports,indent=2))


if __name__=="__main__":
    main()
