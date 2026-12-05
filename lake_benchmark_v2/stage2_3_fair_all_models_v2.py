"""Stage 2/3 nested outer-fold training, validation and native-depth evaluation."""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

from core_no import (
    calibrate_risk, interp_1d_uniform, make_model, compute_coreno_loss, compute_pgnn_loss,
    compute_probconserv_loss, compute_aphynity_loss,
)
from lake_benchmark_v2.common_lake_v2 import (
    LakeV2GPUBundle, depth_to_u, START_DAY, N_DAYS_GRID, Z_SCALE_LOG, U_DENOM,
)
from lake_benchmark_v2.evaluate import evaluate_predictions_all_tiers
from lake_benchmark_v2.nested import OUTER, parse_folds, writable_dir, write_stage_index
from core_no import DEFAULT_GATE, add_gate_arguments, gate_config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NEURAL_MODELS_V2 = [
    "Abl_wo_Action", "Abl_FixedLambda1", "Localized_FNO_PriorResidual","APHYNITY_FullPrior","ProbConserv_FullPriorLearnedMean",
    "CoReNO", "Transolver_PriorResidual", "FNO_PriorResidual", "TCN_PriorResidual", "Abl_wo_Warp", "Abl_wo_Proto", "Abl_wo_OrthoProj",
    "APHYNITY_Hybrid", "Localized_FNO", "Abl_StaticDistGate", "ProbConserv_LearnedMean", "Operator_ProbConserv",
    "TCN",
    "TCN_MultiTask",
    "Mamba_MultiTask",
    "DeepONet", "DeepONet_PriorResidual",
    "FNO1D",
    "PatchTST",
    "PGNN_PhysLoss",
    "Abl_wo_SupportGate",
    "Abl_wo_Physics",
    "Abl_wo_HystGate",
    "NaiveAdditiveHybrid",
]

MULTITASK_SET = {
    "Abl_wo_Action", "Abl_FixedLambda1", "Localized_FNO_PriorResidual","APHYNITY_FullPrior","ProbConserv_FullPriorLearnedMean",
    "Abl_wo_JSGate", "CoReNO_v3", "CoReNO_v2_StaticGate", "Transolver_PriorResidual",
    "Abl_wo_HystGate", "FNO_PriorResidual", "TCN_PriorResidual", "Abl_wo_Warp", "Abl_wo_Proto", "Abl_wo_OrthoProj",
    "DeepONet_PriorResidual", "FNO1D", "DeepONet", "PatchTST", "CoReNO", "TCN_MultiTask", "Mamba_MultiTask", "PGNN_PhysLoss",
    "Localized_FNO", "Abl_StaticDistGate", "ProbConserv_LearnedMean", "Operator_ProbConserv", "APHYNITY_Hybrid",
    "Abl_wo_SupportGate", "Abl_wo_Physics", "Abl_wo_DiffeoHead",
}


@torch.no_grad()
def predict_lake_native(model: torch.nn.Module, bundle: LakeV2GPUBundle, prof_mask: np.ndarray, batch_size: int = 2048, return_gate=False):
    """Evaluate EVERY native observed depth (5.62M points, zero subsampling) on arbitrary query depths."""
    model.eval()
    p_ids = np.flatnonzero(prof_mask)
    starts = bundle.packed["prof_starts"].numpy()
    ends = bundle.packed["prof_ends"].numpy()
    z_all = bundle.packed["depth"].numpy()
    oi, values = [], []
    profile_rows, gates, distances = [], [], []
    # Group by ragged query length to evaluate the continuous DeepONet trunk at
    # exactly the same native depths as all grid-based decoders.
    for count in np.unique(ends[p_ids]-starts[p_ids]):
        ids = p_ids[(ends[p_ids]-starts[p_ids])==count]
        block = max(1,min(batch_size,65536//max(int(count),1)))
        for k in range(0,len(ids),block):
            rows = ids[k:k+block]
            sub = torch.as_tensor(rows,device=device)
            idx = starts[rows,None]+np.arange(count)
            coords = depth_to_u(torch.as_tensor(z_all[idx],device=device))
            inputs = bundle.fetch_batch(sub,st_dropout=0.)
            with torch.amp.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
                out = model(*inputs,s_query=coords,quad_weights=bundle.quadrature(sub))
            if return_gate:
                profile_rows.append(rows)
                gates.append(out["lambda_sup"].float().cpu().numpy())
                distances.append(model.support_gate.mahalanobis_sq(inputs[2]).flatten().cpu().numpy())
            oi.append(idx.ravel())
            values.append(out["u_query"].float().clamp(-.2,42.).cpu().numpy().ravel())
    result = np.concatenate(oi),np.concatenate(values)
    if return_gate:
        rows = np.concatenate(profile_rows)
        if not np.array_equal(np.sort(rows), p_ids):
            raise ValueError("Incomplete profile gate coverage")
        return (*result, (rows,np.concatenate(gates),np.concatenate(distances)))
    return result


def train_one_lake_model(
    name: str,
    bundle: LakeV2GPUBundle,
    tr_group_mask: np.ndarray,
    va_group_mask: np.ndarray,
    seed: int = 13,
    n_steps: int = 10000,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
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

    model = make_model(
        name,
        forcing_ch=bundle.forcing_ch,
        static_dim=bundle.static_dim,
        support_dim=bundle.support_dim,
        phys_ch=4, hyst_dim=6, d=d, nz=32,
        u_scale=15.0, u_shift=12.0, M_mean=12.0, M_shape=14.0,
        seq_len=64, dilations=(1, 2, 4, 8, 16, 32), hyst_lags=(7, 15, 30),
        has_inversion_regime=bool(((bundle.lbl_inv_gpu[tr_p_ids]>.5) & (bundle.lbl_valid_gpu[tr_p_ids]>.5)).any()),conserved_zero_moment=False,
        **(gate or DEFAULT_GATE),
    ).to(device)

    # Fit static standardization & Mahalanobis support gate STRICTLY on training fold!
    samp_fit = torch.tensor(rng.choice(tr_p_ids, size=min(32768, len(tr_p_ids)), replace=False), device=device, dtype=torch.long)
    _, st_fit, sup_fit, _, hyst_fit = bundle.fetch_batch(samp_fit, st_dropout=0.0)
    model.fit_support_and_stats(st_fit, sup_fit, phys_hyst_train=hyst_fit)
    if hasattr(model,"fit_residual_scale"):
        # Accumulate the empirical residual scale over all masked training queries.
        ss = torch.zeros((),device=device,dtype=torch.float64)
        count = torch.zeros_like(ss)
        for ids in np.array_split(tr_p_ids, max(1,math.ceil(len(tr_p_ids)/512))):
            ix = torch.as_tensor(ids,device=device)
            pg = bundle.fetch_batch(ix,st_dropout=0.)[3]
            prior = (interp_1d_uniform(pg[...,0].float(),depth_to_u(bundle.z_pad_gpu[ix].float()))
                     if model.use_physics else torch.full_like(bundle.t_pad_gpu[ix],model.u_shift))
            mask = bundle.m_pad_gpu[ix]
            ss += ((prior-bundle.t_pad_gpu[ix]).square()*mask).sum(dtype=torch.float64)
            count += mask.sum()
        model.train_residual_mse.copy_((ss/count.clamp_min(1)).clamp_min(1e-10))

    # Run eager mode by default on CUDA: complex FFT operators in DepthFNO trigger Inductor fallbacks/PassManager errors on sm_120.
    train_model = model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    va_sub = torch.tensor(rng.choice(va_p_ids, size=min(16384, len(va_p_ids)), replace=False), device=device, dtype=torch.long)

    use_mt = name in MULTITASK_SET
    best_val = 1e9
    best_state = None
    model.train()

    @torch.no_grad()
    def validation_mse(profile_stats=False):
        rows = []
        sq_err = cnt_err = 0.0
        with torch.no_grad():
            for k in range(0, len(va_sub), 2048):
                vp = va_sub[k:k + 2048]
                ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
                zp = bundle.z_pad_gpu[vp].float()
                tp = bundle.t_pad_gpu[vp].float()
                mp = bundle.m_pad_gpu[vp].float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ov = model(ms, sv, spv, pg, ph, s_query=depth_to_u(zp), quad_weights=bundle.quadrature(vp))
                pt = torch.clamp(ov["u_query"].float(), -0.2, 42.0)
                if profile_stats:
                    d2 = model.support_gate.mahalanobis_sq(spv).flatten()
                    rows.append(torch.stack((((pt-tp).square()*mp).sum(1), mp.sum(1), d2)))
                    continue
                sq_err += float((((pt - tp) ** 2) * mp).sum().item())
                cnt_err += float(mp.sum().item())
        return torch.cat(rows, 1).cpu().numpy() if profile_stats else sq_err/max(cnt_err,1.)

    for step in range(1, n_steps + 1):
        if (step - 1) % 500 == 0:
            draws = rng.choice(tr_p_ids, size=(min(500, n_steps - step + 1), batch_size), replace=True, p=tr_prob)
            draws_gpu = torch.tensor(draws, device=device, dtype=torch.long)
        p_idx = draws_gpu[(step - 1) % 500]
        # EQUAL st_dropout = 0.10 across ALL models!
        met_seq, st_inv, sup_vec, pde_g, pde_h = bundle.fetch_batch(p_idx, st_dropout=0.10)
        z_p = bundle.z_pad_gpu[p_idx].float()
        u_q = depth_to_u(z_p)
        t_p = bundle.t_pad_gpu[p_idx].float()
        m_p = bundle.m_pad_gpu[p_idx].float()
        w_band = torch.where((z_p >= 3.0) & (z_p <= 25.0), 1.35, 1.0)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            quad = bundle.quadrature(p_idx)
            out = train_model(met_seq, st_inv, sup_vec, pde_g, pde_h, s_query=u_q, quad_weights=quad)
            if name == "PGNN_PhysLoss":
                loss = compute_pgnn_loss(
                    out, pde_g, quad, u_q, t_p, m_p,
                    lbl_valid=bundle.lbl_valid_gpu[p_idx], lbl_struct=bundle.lbl_strat_gpu[p_idx],
                    lbl_collapse=bundle.lbl_iso_gpu[p_idx], lbl_inv=bundle.lbl_inv_gpu[p_idx],
                    lbl_trans=bundle.lbl_turn_gpu[p_idx], lbl_front_s=bundle.lbl_zth_u_gpu[p_idx],
                    point_weights=w_band, use_multitask=True, huber_beta=1.0,
                )
            elif name in ("Operator_ProbConserv","ProbConserv_LearnedMean","ProbConserv_FullPriorLearnedMean"):
                loss = compute_probconserv_loss(
                    out, u_q, t_p, m_p,
                    lbl_valid=bundle.lbl_valid_gpu[p_idx], lbl_struct=bundle.lbl_strat_gpu[p_idx],
                    lbl_collapse=bundle.lbl_iso_gpu[p_idx], lbl_inv=bundle.lbl_inv_gpu[p_idx],
                    lbl_trans=bundle.lbl_turn_gpu[p_idx], lbl_front_s=bundle.lbl_zth_u_gpu[p_idx],
                    point_weights=w_band, use_multitask=True, huber_beta=1.0,
                )
            elif name in ("APHYNITY_Hybrid","APHYNITY_SnapshotResidual","APHYNITY_FullPrior"):
                loss = compute_aphynity_loss(
                    out, quad, u_q, t_p, m_p,
                    lbl_valid=bundle.lbl_valid_gpu[p_idx], lbl_struct=bundle.lbl_strat_gpu[p_idx],
                    lbl_collapse=bundle.lbl_iso_gpu[p_idx], lbl_inv=bundle.lbl_inv_gpu[p_idx],
                    lbl_trans=bundle.lbl_turn_gpu[p_idx], lbl_front_s=bundle.lbl_zth_u_gpu[p_idx],
                    point_weights=w_band, use_multitask=True, huber_beta=1.0,
                )
            else:
                loss = compute_coreno_loss(
                    out, u_q, t_p, m_p,
                    lbl_valid=bundle.lbl_valid_gpu[p_idx], lbl_struct=bundle.lbl_strat_gpu[p_idx],
                    lbl_collapse=bundle.lbl_iso_gpu[p_idx], lbl_inv=bundle.lbl_inv_gpu[p_idx],
                    lbl_trans=bundle.lbl_turn_gpu[p_idx], lbl_front_s=bundle.lbl_zth_u_gpu[p_idx],
                    point_weights=w_band, use_multitask=use_mt, huber_beta=1.0,
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % max(1000, n_steps // 4) == 0 or step == n_steps:
            model.eval()
            vr = math.sqrt(validation_mse())
            if vr < best_val:
                best_val = vr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    model.validation = dict(best_rmse=best_val)
    if hasattr(model, "lambda_act"):
        model.validation.update(lambda_act=model.lambda_act, fixed_lambda_one=model.fixed_lambda_one)
    if hasattr(model, "fit_epistemic_baseline") and model.use_support_gate and not model.static_gate and not model.fixed_lambda_one:
        with torch.no_grad():
            n_eb = min(16384, len(tr_p_ids))
            eb_ids = torch.tensor(rng.choice(tr_p_ids, size=n_eb, replace=False), device=device, dtype=torch.long)
            v_chunks = []
            for k in range(0, n_eb, 2048):
                vp = eb_ids[k:k+2048]
                ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ov_tr = model(ms, sv, spv, pg, ph, quad_weights=bundle.quadrature(vp))
                v_chunks.append(ov_tr["v_epist"].float())
            model.fit_epistemic_baseline(torch.cat(v_chunks))
            model.validation["train_epist_median"] = float(model.train_epist_median.item())
    if hasattr(model,"risk_coefficients") and model.use_support_gate and not model.static_gate and not model.fixed_lambda_one:
        model.validation.update(calibrate_risk(model, lambda: validation_mse(profile_stats=True), tau_mults=(0.75, 0.88, 1.0), var_floor_mults=(0.0, 0.5, 1.0)))
    print(f"  [{tag}] DONE in {time.time()-t0:.1f}s | best_val={best_val:.4f}", flush=True)
    return model


def build_invariant_xgb_features(bundle: LakeV2GPUBundle, obs_idx: np.ndarray) -> np.ndarray:
    """Strictly symmetry-invariant tabular features for XGBoost-Huber (ZERO sin/cos(lat,lon), ZERO hem!)."""
    ends = bundle.packed["prof_ends"].numpy()
    p_idx = np.searchsorted(ends, obs_idx, side="right")
    gidx = bundle.prof_gidx_np[p_idx]
    days = bundle.packed["day"].numpy()[obs_idx]
    z = bundle.packed["depth"].numpy()[obs_idx]
    H_eff = bundle.bench["h_eff_ext"].values[gidx]
    cells = bundle.bench["cell_idx"].values[gidx]
    lats = bundle.bench["lat"].fillna(0.0).values[gidx]

    grid_np = bundle.grid_gpu.cpu().numpy().astype(np.float32)
    def weather(lag,columns):
        t = days-START_DAY-lag
        x = grid_np[np.clip(t,0,len(grid_np)-1),cells][:,columns]
        x[(t<0)|(t>=len(grid_np))] = 0
        return x
    m0 = weather(0,slice(None))
    m7 = weather(7,[0,4,7,9])
    m30 = weather(30,[0,4,7])
    m90 = weather(90,[0,7])

    st_np = bundle.st_group_gpu.cpu().numpy()[gidx]  # 24 strictly invariant dims
    phase = 2.0 * math.pi * (days - 10957.0) / 365.2425 + np.where(lats < 0.0, math.pi, 0.0)
    z_feats = np.column_stack([
        z, np.log1p(np.maximum(z, 0.0)), np.clip(z / np.maximum(H_eff, 0.5), 0.0, 2.0),
        np.sin(phase), np.cos(phase),
    ]).astype(np.float32)
    return np.hstack([z_feats, m0, m7, m30, m90, st_np]).astype(np.float32)


def main():
    from lake_benchmark_v2.stage4_loco_fair_v2 import run_suite_v2
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity_grouped",action="store_true",default=True,help="Physical entity isolation (always enabled in nested_v3)")
    parser.add_argument("--full_nested",action="store_true")
    parser.add_argument("--n_steps",type=int,default=5000)
    parser.add_argument("--batch_size",type=int,default=2048)
    parser.add_argument("--lr",type=float,default=.002)
    parser.add_argument("--folds", help="Comma-separated outer folds (default all five)")
    parser.add_argument("--out_tag", default="nested_v32")
    parser.add_argument("--merge_existing", action="store_true")
    parser.add_argument("--raw_depths", action="store_true", help="Historical morphology sensitivity")
    parser.add_argument("--models",default="")
    parser.add_argument("--skip_xgb",action="store_true")
    parser.add_argument("--no_save_preds",action="store_true")
    add_gate_arguments(parser)
    args = parser.parse_args()
    gate = gate_config(args)
    models = args.models.split(",") if args.models else NEURAL_MODELS_V2
    folder = writable_dir(V2_DIR,gate,args.n_steps,args.batch_size,args.lr,args.out_tag)
    for name in (parse_folds(args.folds) if args.folds else OUTER):
        run_suite_v2(name,gate,models,args.n_steps,args.batch_size,args.lr,args.skip_xgb,
                     args.out_tag,args.merge_existing,args.raw_depths,save_preds=not args.no_save_preds)
    write_stage_index(folder, outer=True)


if __name__=="__main__":
    main()
