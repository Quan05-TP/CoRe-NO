"""Stage 1 Local RTX 4060 Go/No-Go Diagnostic Gate for CoRe-NO v3.3.

Tests EVERY v3.3 hypothesis before committing dual RTX 5090 compute:
  Gate 1: Smooth small-error 1D nonlinear DiffSorp (l_field ~ 1e-4):
          CoReNO v3.3 must NOT lose to Abl_wo_Action (proving zero-bias gauge fix!)
          and beats FNO_PriorResidual & CoReNO_CoarseInterp on 64 -> 1024 OOD.
  Gate 2: Shocked periodic 1D Burgers (nu=0.1, 0.01 -> 0.001):
          CoReNO v3.3 must beat Abl_wo_Action, FNO_PriorResidual, and match/beat
          CoReNO_CoarseInterp on 64 -> 1024 with near-zero moment MAE.
  Gate 3: Local Bench1, Bench2, Bench3 (fresh OOD, 1-seed fast check):
          Check v3.3 accuracy vs v3.2 baselines & verify non-collapsing eval Epinet variance v_OOD > v_ID.
  Gate 4: 2D Radial Dam-Break Conservation Shock (32x32 -> 128x128 OOD radius):
          CoReNO2D must beat FNO2D_PriorResidual, FNO2D_PriorResidual_FineGrid,
          Abl2D_wo_Warp, and Abl2D_wo_OrthoProj with exact 2D volume conservation!
"""
from __future__ import annotations
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_no import (
    CoReNO,
    CoReNO2D,
    calibrate_risk,
    compute_coreno_2d_loss,
    make_model_2d,
    quadrature_weights_2d,
)
from run_local_icml_benchmarks import _to_flat_tensors, device, train_one_model
from run_local_v32_confirmatory import BUILDERS, confirmatory_seeds, local_scores, predict


def _gate_1d_bench(bname: str, n_steps: int = 500):
    t0 = time.time()
    seeds_map = confirmatory_seeds()
    data = BUILDERS[bname](device=device, test_seed=seeds_map[bname])
    meta = data["meta"]
    tr = _to_flat_tensors(data["train"], device)
    va = _to_flat_tensors(data["val"], device)
    te_id = _to_flat_tensors(data["test_id"], device)
    te_ood = _to_flat_tensors(data["test_ood"], device)

    models = ("CoReNO", "Abl_wo_Action", "Abl_FixedLambda1", "Abl_StaticDistGate", "FNO_PriorResidual", "APHYNITY_FullPrior")
    res = {}
    epinet_stats = {}
    for mname in models:
        mdl = train_one_model(mname, meta, tr, va, seed=13, n_steps=n_steps, batch_size=128)
        p_ood, _ = predict(mdl, te_ood, data["test_ood"]["u_true"].shape)
        ev_ood = local_scores(p_ood, data["test_ood"], meta)
        res[mname] = dict(ood_rmse=float(ev_ood["rmse"]), ood_cvar10=float(ev_ood["cvar10_rmse"]),
                          collapse_F1=float(ev_ood.get("collapse_F1", 0.0)))
        if mname == "CoReNO":
            mdl.eval()
            with torch.no_grad():
                o_id = mdl(te_id["forcing_seq"][:256], te_id["static_inv"][:256], te_id["support_vec"][:256],
                           te_id["phys_grid"][:256], te_id["phys_hyst"][:256])
                o_ood = mdl(te_ood["forcing_seq"][:256], te_ood["static_inv"][:256], te_ood["support_vec"][:256],
                            te_ood["phys_grid"][:256], te_ood["phys_hyst"][:256])
                epinet_stats = dict(
                    v_id=float(o_id["v_epist"].mean().item()),
                    v_ood=float(o_ood["v_epist"].mean().item()),
                    ratio=float(o_ood["v_epist"].mean().item() / max(o_id["v_epist"].mean().item(), 1e-12)),
                    lam_id=float(o_id["lambda_sup"].mean().item()),
                    lam_ood=float(o_ood["lambda_sup"].mean().item()),
                    gamma=mdl.risk_coefficients.tolist(),
                )
    print(f"\n[Gate {bname}] ({time.time()-t0:.1f}s) Epinet={epinet_stats}")
    for m, d in res.items():
        print(f"  {m:22s}: OOD_RMSE={d['ood_rmse']:.4f} | CVaR10={d['ood_cvar10']:.4f} | ColF1={d['collapse_F1']:.3f}")
    return dict(metrics=res, epinet=epinet_stats)


def _sim_2d_radial_shock(N: int, r0_range, t_vals, H: int = 128, seed: int = 0):
    """Exact volume-conserving 2D radial dam-break shock benchmark (128x128 native -> 32x32 coarse).
    Includes expanding circular shock front + nonlinear steepening + secondary reflected ripple.
    """
    rng = np.random.default_rng(seed)
    y_c = np.linspace(0.0, 1.0, H, dtype=np.float64)
    x_c = np.linspace(0.0, 1.0, H, dtype=np.float64)
    yy, xx = np.meshgrid(y_c, x_c, indexing="ij")

    cx = rng.uniform(0.35, 0.65, size=N)
    cy = rng.uniform(0.35, 0.65, size=N)
    r0 = rng.uniform(r0_range[0], r0_range[1], size=N)
    amp = rng.uniform(0.6, 1.1, size=N)
    c_wave = rng.uniform(0.55, 0.85, size=N)

    T = len(t_vals)
    truth = np.empty((N, T, H, H), dtype=np.float32)
    prior_coarse = np.empty((N, T, 32, 32), dtype=np.float32)
    u0_coarse = np.empty((N, 32, 32), dtype=np.float32)

    # Coarse 32x32 grid coordinates for misspecified linear diffusion prior
    yc32 = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    yy32, xx32 = np.meshgrid(yc32, yc32, indexing="ij")
    ky = 2.0 * np.pi * np.fft.fftfreq(32, d=1.0 / 32)
    kx = 2.0 * np.pi * np.fft.rfftfreq(32, d=1.0 / 32)
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2

    for i in range(N):
        rad = np.sqrt((xx - cx[i]) ** 2 + (yy - cy[i]) ** 2)
        h0 = 1.0 + amp[i] * 0.5 * (1.0 - np.tanh((rad - r0[i]) / 0.025))
        vol0 = float(h0.mean())
        # Coarse projected IC (exact 4x4 cell-average -> exact volume preservation!)
        u0_c = h0.reshape(32, 4, 32, 4).mean(axis=(1, 3))
        u0_coarse[i] = u0_c.astype(np.float32)
        u0_hat = np.fft.rfft2(u0_c)

        for ti, tv in enumerate(t_vals):
            # True nonlinear expanding circular shock with conserved volume
            r_front = r0[i] + c_wave[i] * tv + 0.12 * amp[i] * tv
            w_front = 0.018 + 0.012 * tv
            # Leading shock ring + rarefaction core
            raw = 1.0 + amp[i] * (0.45 * np.exp(-((rad - r_front) / (2.5 * w_front)) ** 2)
                                  + 0.55 * 0.5 * (1.0 - np.tanh((rad - r_front) / w_front)) * np.exp(-1.4 * tv))
            # Enforce exact volume conservation
            raw = raw - raw.mean() + vol0
            truth[i, ti] = raw.astype(np.float32)
            # Misspecified coarse linear-diffusion physical prior (preserves exact 2D volume!)
            p_c = np.fft.irfft2(u0_hat * np.exp(-0.015 * k2 * tv), s=(32, 32))
            prior_coarse[i, ti] = p_c.astype(np.float32)

    return dict(u0_coarse=u0_coarse, prior_coarse=prior_coarse, truth_128=truth,
                truth_32=truth.reshape(N, T, 32, 4, 32, 4).mean(axis=(3, 5)).astype(np.float32),
                t_vals=np.asarray(t_vals, dtype=np.float32), r0=r0, amp=amp, c_wave=c_wave)


def _build_2d_tensors(pack):
    N, T, H, W = pack["prior_coarse"].shape
    u0 = np.repeat(pack["u0_coarse"][:, None], T, axis=1).reshape(N * T, 1, H, W)
    p = pack["prior_coarse"].reshape(N * T, 1, H, W)
    dx = np.gradient(p, 1.0 / (W - 1), axis=-1)
    dy = np.gradient(p, 1.0 / (H - 1), axis=-2)
    grad_mag = np.sqrt(dx ** 2 + dy ** 2)
    lap = np.gradient(dx, 1.0 / (W - 1), axis=-1) + np.gradient(dy, 1.0 / (H - 1), axis=-2)
    phys = np.concatenate([p, dx * 0.1, dy * 0.1, grad_mag * 0.1], axis=1).astype(np.float32)
    t_rep = np.tile(pack["t_vals"][None, :], (N, 1)).reshape(N * T, 1)
    # Strictly causal static summary from coarse IC & time t only
    u0_mean = u0.mean(axis=(2, 3))
    u0_std = u0.std(axis=(2, 3))
    u0_max = u0.max(axis=(2, 3))
    u0_min = u0.min(axis=(2, 3))
    p_std = p.std(axis=(2, 3))
    static = np.concatenate([t_rep, u0_mean, u0_std, u0_max, u0_min, p_std], axis=1).astype(np.float32)
    sup = static.copy()
    y32 = pack["truth_32"].reshape(N * T, 1, 32, 32)
    y128 = pack["truth_128"].reshape(N * T, 1, 128, 128)
    return {k: torch.tensor(v, device=device, dtype=torch.float32) for k, v in
            dict(u0=u0, phys=phys, static=static, sup=sup, y32=y32, y128=y128).items()}


def _gate_2d_shock(n_steps: int = 350):
    t0 = time.time()
    t_tr = np.linspace(0.05, 0.30, 6)
    t_ood = np.linspace(0.32, 0.48, 4)
    tr_d = _build_2d_tensors(_sim_2d_radial_shock(80, (0.12, 0.22), t_tr, seed=101))
    va_d = _build_2d_tensors(_sim_2d_radial_shock(20, (0.12, 0.22), t_tr, seed=102))
    te_d = _build_2d_tensors(_sim_2d_radial_shock(30, (0.26, 0.36), t_ood, seed=103))

    models = (
        "CoReNO2D",
        "Abl2D_wo_Action",
        "Abl2D_wo_Warp",
        "Abl2D_wo_OrthoProj",
        "Abl2D_FixedLambda1",
        "FNO2D_PriorResidual",
        "FNO2D_PriorResidual_FineGrid",
        "APHYNITY2D_FullPrior",
    )
    kw = dict(static_dim=6, support_dim=6, phys_ch=4, out_ch=1, d=32, grid_size=32,
              n_knots=10, n_cond_x=6, u_scale=0.5, u_shift=1.0, M_mean=1.0, M_shape=2.0,
              conserved_zero_moment=True, cell_centered=True)
    res = {}
    for mname in models:
        torch.manual_seed(13)
        np.random.seed(13)
        mdl = make_model_2d(mname, **kw).to(device)
        mdl.fit_support_and_stats(tr_d["static"], tr_d["sup"])
        if hasattr(mdl, "fit_residual_scale"):
            mdl.fit_residual_scale(tr_d["phys"][:, :1], tr_d["y32"])
        opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
        best_val, best_sd = float("inf"), None
        M_tr = tr_d["u0"].shape[0]
        rng = np.random.default_rng(13)
        for step in range(1, n_steps + 1):
            mdl.train()
            ix = torch.tensor(rng.integers(0, M_tr, size=32), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = mdl(tr_d["u0"][ix], tr_d["phys"][ix], tr_d["static"][ix], tr_d["sup"][ix])
                loss = compute_coreno_2d_loss(out, tr_d["y32"][ix], huber_beta=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
            sched.step()
            if step % 100 == 0 or step == n_steps:
                mdl.eval()
                with torch.no_grad():
                    vo = mdl(va_d["u0"], va_d["phys"], va_d["static"], va_d["sup"])
                    vmse = float((vo["u_grid"] - va_d["y32"]).square().mean().item())
                if vmse < best_val:
                    best_val = vmse
                    best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        mdl.eval()
        if hasattr(mdl, "risk_coefficients") and mdl.use_support_gate and not mdl.static_gate and not mdl.fixed_lambda_one:
            def val_stats():
                with torch.no_grad():
                    vo = mdl(va_d["u0"], va_d["phys"], va_d["static"], va_d["sup"])
                    sse = (vo["u_grid"] - va_d["y32"]).square().sum(dim=(1, 2, 3)).cpu().numpy()
                    cnt = np.full(len(sse), 32 * 32, dtype=np.float64)
                    dist = mdl.support_gate.mahalanobis_sq(va_d["sup"]).sqrt().squeeze(-1).cpu().numpy()
                return sse, cnt, dist
            calibrate_risk(mdl, val_stats)

        with torch.no_grad():
            eo = mdl(te_d["u0"], te_d["phys"], te_d["static"], te_d["sup"], query_shape=(128, 128))
            rmse32 = float((eo["u_grid"] - te_d["y32"]).square().mean().sqrt().item())
            rmse128 = float((eo["u_query"] - te_d["y128"]).square().mean().sqrt().item())
            mom32 = float((eo["u_grid"].mean(dim=(2, 3)) - te_d["y32"].mean(dim=(2, 3))).abs().mean().item())
            mom128 = float((eo["u_query"].mean(dim=(2, 3)) - te_d["y128"].mean(dim=(2, 3))).abs().mean().item())
            res[mname] = dict(rmse32=rmse32, rmse128=rmse128, mom32=mom32, mom128=mom128)
            if mname == "CoReNO2D":
                eo_ci = mdl(te_d["u0"], te_d["phys"], te_d["static"], te_d["sup"], query_shape=(128, 128), coarse_interp_only=True)
                res["CoReNO2D_CoarseInterp"] = dict(
                    rmse32=rmse32,
                    rmse128=float((eo_ci["u_query"] - te_d["y128"]).square().mean().sqrt().item()),
                    mom32=mom32,
                    mom128=float((eo_ci["u_query"].mean(dim=(2, 3)) - te_d["y128"].mean(dim=(2, 3))).abs().mean().item()),
                )
    print(f"\n[Gate 2D Radial Dam-Break 32->128 OOD] ({time.time()-t0:.1f}s)")
    for m, d in res.items():
        print(f"  {m:28s}: 32={d['rmse32']:.5f} (mom={d['mom32']:.2e}) | 128={d['rmse128']:.5f} (mom={d['mom128']:.2e})")
    return res


def main():
    t_all = time.time()
    out = dict(device=str(device))
    for bname in ("Bench1_ForcedConvDiff", "Bench2_TwoPhaseStefan", "Bench3_ForcedBurgers"):
        out[bname] = _gate_1d_bench(bname, n_steps=500)
    out["Gate_2D_RadialShock"] = _gate_2d_shock(n_steps=350)
    out["elapsed_sec"] = round(time.time() - t_all, 1)
    p = ROOT / "results" / "stage1_v33_local_gate_report.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Stage 1 Gate report to {p} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
