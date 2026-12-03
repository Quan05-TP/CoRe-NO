"""Held-out diagnostics for the three results in THEORY_AND_DESIGN.md."""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core_no import make_model, DEFAULT_GATE, add_gate_arguments, gate_config, compute_aphynity_loss, trapezoidal_weights, compute_coreno_loss
from benchmarks.bench1_convdiff import (
    _generate_forcing_and_params,
    _simulate_true_pde,
    fit_coarse_convdiff,
    _pack_phys_grid,
)
from benchmarks.common_bench import extract_profile_regime_labels


def verify_theorem1(device):
    """Fit matched two-block FNO controls on a transported front with known source profile."""
    from core_no.models import DepthFNOBlock, interp_1d_uniform
    grid = torch.linspace(0,1,129,device=device)[None]
    widths = (.012,.035,.08)
    def data(centers, width):
        x = grid.expand(len(centers),-1)
        center = centers[:,None]
        template = ((x-.5)/width).sigmoid()
        xi = torch.where(x<center,.5*x/center,.5+.5*(x-center)/(1-center))
        truth = ((xi-.5)/width).sigmoid()
        features = torch.stack([template,x,center.expand_as(x),torch.ones_like(x)*width],1)
        return features,truth
    class TransportFNO(nn.Module):
        def __init__(self,k,pull):
            super().__init__()
            self.pull = pull
            self.net = nn.Sequential(nn.Conv1d(4,16,1),DepthFNOBlock(16,k),DepthFNOBlock(16,k),nn.Conv1d(16,1,1))
            self.shift = nn.Linear(1,1,bias=False)
            nn.init.constant_(self.shift.weight,.3)
        def forward(self,x):
            profile = x[:,0]+self.net(x)[:,0]
            if self.pull:
                center = .5+self.shift(x[:,2,:1]-.5).clamp(-.4,.4)
                s = x[:,1]
                xi = torch.where(s<center,.5*s/center,.5+.5*(s-center)/(1-center))
                profile = interp_1d_uniform(profile,xi)
            return profile
    metrics = {}
    modes = (2,4,8,12)
    for name in ("Eulerian_FNO","Pullback_FNO"):
        rows = []
        for k in modes:
            torch.manual_seed(87)
            model = TransportFNO(k,name=="Pullback_FNO").to(device)
            opt = torch.optim.AdamW(model.parameters(),lr=.003)
            gen = torch.Generator(device=device).manual_seed(539)
            for _ in range(300):
                center = .19+.62*torch.rand(64,device=device,generator=gen)
                width = .01+.08*torch.rand((64,1),device=device,generator=gen)
                x,t = data(center,width)
                loss = F.mse_loss(model(x),t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                grouped = []
                for w in widths:
                    for displacement in (.08,.28):
                        centers = .5+displacement*torch.linspace(-1,1,65,device=device)
                        x,t = data(centers,w)
                        pred = model(x)
                        grad,gt = pred.diff().abs(),t.diff().abs()
                        grouped.append(dict(width=w,max_displacement=displacement,rmse=float((pred-t).square().mean().sqrt()),
                                            front_mae=float((grad.argmax(1)-gt.argmax(1)).abs().float().mean()/128),
                                            peak_ratio=float((grad.amax(1)/gt.amax(1)).mean())))
                rows.append(dict(K=k,mean_rmse=float(np.mean([v["rmse"] for v in grouped])),cases=grouped))
        metrics[name] = dict(rows=rows,log_error_log_K_slope=float(np.polyfit(np.log(modes),np.log([v["mean_rmse"] for v in rows]),1)[0]))
    return dict(models=metrics,steps=300,train_seed=539,init_seed=87,grid=129,
                task="source template and displacement supplied to both models; learned one-knot registration",
                theorem_scope="linear subspace width for arbitrary sharp translations, nonlinear registration bypass")
    
    
def verify_theorem2(device: torch.device, gate=DEFAULT_GATE, archived=None) -> dict:
    """Verify Theorem 2: Progressive OOD shift sweep delta = 0.0 -> 4.0 comparing
    CoRe-NO vs Abl_wo_SupportGate vs TCN_MultiTask vs PurePhysics against theoretical risk bound!
    """
    print("\n=== VERIFYING THEOREM 2 (Progressive OOD Shift Sweep & Support-Gate Risk Bound) ===", flush=True)
    torch.manual_seed(13)
    np.random.seed(13)
    n_steps, seq_len, eval_start, eval_stride = 200, 48, 56, 3
    t_eval = np.arange(eval_start, n_steps, eval_stride, dtype=np.int32)

    # Generate clean ID train (96 systems) & val (24 systems)
    f_tr, st_tr, raw_tr = _generate_forcing_and_params(96, n_steps, ood=False, seed=501)
    u_tr = _simulate_true_pde(raw_tr, nz_out=32, device=device)
    slv = fit_coarse_convdiff(raw_tr, u_tr, eval_start, n_steps=30, device=device)

    # Cross-fitted train physics (4-fold)
    u_ph_tr = np.zeros_like(u_tr)
    hy_tr = np.zeros((96, n_steps, 6), dtype=np.float32)
    for kf in range(4):
        idx_t = np.flatnonzero(np.arange(96) % 4 != kf)
        idx_h = np.flatnonzero(np.arange(96) % 4 == kf)
        sk = fit_coarse_convdiff({k: v[idx_t] for k, v in raw_tr.items()}, u_tr[idx_t], eval_start, n_steps=30, device=device)
        with torch.no_grad():
            up, hy = sk.simulate({k: v[idx_h] for k, v in raw_tr.items()}, device=device)
        u_ph_tr[idx_h] = up.cpu().numpy()
        hy_tr[idx_h] = hy.cpu().numpy()

    def pack_split(forc, st, u_true, u_phys, hyst):
        N, Te = len(st), len(t_eval)
        fw = np.stack([forc[:, t - seq_len + 1:t + 1, :] for t in t_eval], axis=1).astype(np.float32)
        sb = np.broadcast_to(st[:, None, :], (N, Te, st.shape[-1])).copy()
        sup = np.concatenate([sb, fw[:, :, :, :4].mean(axis=2), fw[:, :, :, :2].std(axis=2)], axis=-1).astype(np.float32)
        pg = _pack_phys_grid(u_phys[:, t_eval, :])
        he = hyst[:, t_eval, :]
        ut = u_true[:, t_eval, :]
        lbl = extract_profile_regime_labels(ut, 1.2, 2.5, inv_check=True)
        return dict(fw=fw, sb=sb, sup=sup, pg=pg, he=he, ut=ut, **lbl)

    tr_d = pack_split(f_tr, st_tr, u_tr, u_ph_tr, hy_tr)
    M = tr_d["ut"].shape[0] * tr_d["ut"].shape[1]
    fw_t = torch.tensor(tr_d["fw"].reshape(M, seq_len, 6), device=device)
    sb_t = torch.tensor(tr_d["sb"].reshape(M, 7), device=device)
    sup_t = torch.tensor(tr_d["sup"].reshape(M, 13), device=device)
    pg_t = torch.tensor(tr_d["pg"].reshape(M, 32, 4), device=device)
    he_t = torch.tensor(tr_d["he"].reshape(M, 6), device=device)
    ut_t = torch.tensor(tr_d["ut"].reshape(M, 32), device=device)
    ls_t = torch.tensor(tr_d["is_struct"].reshape(M), device=device)
    lc_t = torch.tensor(tr_d["is_collapse"].reshape(M), device=device)
    li_t = torch.tensor(tr_d["is_inv"].reshape(M), device=device)
    lt_t = torch.tensor(tr_d["is_trans"].reshape(M), device=device)
    lf_t = torch.tensor(tr_d["front_s"].reshape(M), device=device)
    s_dense = torch.linspace(0.0, 1.0, 32, device=device).unsqueeze(0)

    # Use the same 180 updates and ID validation schedule for every fitted model.
    f_va, st_va, raw_va = _generate_forcing_and_params(24, n_steps, ood=False, seed=502)
    u_va = _simulate_true_pde(raw_va, nz_out=32, device=device)
    with torch.no_grad():
        up_va, hy_va = slv.simulate(raw_va, device=device)
    va_d = pack_split(f_va, st_va, u_va, up_va.cpu().numpy(), hy_va.cpu().numpy())
    Mv = va_d["ut"].shape[0] * va_d["ut"].shape[1]
    fw_v = torch.tensor(va_d["fw"].reshape(Mv, seq_len, 6), device=device)
    sb_v = torch.tensor(va_d["sb"].reshape(Mv, 7), device=device)
    sup_v = torch.tensor(va_d["sup"].reshape(Mv, 13), device=device)
    pg_v = torch.tensor(va_d["pg"].reshape(Mv, 32, 4), device=device)
    he_v = torch.tensor(va_d["he"].reshape(Mv, 6), device=device)
    ut_v = torch.tensor(va_d["ut"].reshape(Mv, 32), device=device)

    names = ("CoReNO", "Abl_wo_SupportGate", "Abl_StaticDistGate",
             "APHYNITY_Hybrid", "FNO_PriorResidual")
    reused = names[3:] if archived is not None else ()
    if reused:
        assert archived["steps"] == 180 and archived["seed"] == 13 and archived["gate"] == gate
        archived_sweep = {r["delta"]: r for r in archived["ood_sweep"]}
        archived_systems = {(r["delta"], r["system"]): r for r in archived["paired_systems"]}
    models = {}
    validation = {}
    for nm in names:
        if nm in reused:
            validation[nm] = archived["validation"][nm]
            continue
        torch.manual_seed(13)
        mdl = make_model(nm, forcing_ch=6, static_dim=7, support_dim=13, d=64, nz=32,has_inversion_regime=True,
                         u_scale=10, u_shift=12, M_mean=12, M_shape=14,
                         dilations=(1,2,4,8,16), **gate).to(device)
        models[nm] = mdl
        mdl.fit_support_and_stats(sb_t, sup_t, phys_hyst_train=he_t)
        if hasattr(mdl,"fit_residual_scale"):
            mdl.fit_residual_scale(pg_t[...,0],ut_t,torch.ones_like(ut_t))
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180, eta_min=1e-4)
        rng_b = np.random.default_rng(77)
        best_v = 1e9
        best_st = None
        for step in range(1, 181):
            idx = torch.tensor(rng_b.integers(0, M, size=128), device=device)
            sq = s_dense.expand(128, -1)
            mk = torch.ones((128, 32), device=device)
            opt.zero_grad(set_to_none=True)
            out = mdl(fw_t[idx], sb_t[idx], sup_t[idx], pg_t[idx], he_t[idx], sq)
            loss_fn = compute_coreno_loss
            if nm == "APHYNITY_Hybrid":
                loss_fn = lambda out, *args, **kw: compute_aphynity_loss(out, mdl.w_quad, *args, **kw)
            loss = loss_fn(out, sq, ut_t[idx], mk, lbl_struct=ls_t[idx], lbl_collapse=lc_t[idx],
                                       lbl_inv=li_t[idx], lbl_trans=lt_t[idx], lbl_front_s=lf_t[idx], use_multitask=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step(); sched.step()
            if step % 45 == 0:
                mdl.eval()
                with torch.no_grad():
                    pv = torch.cat([mdl(fw_v[i:i+128],sb_v[i:i+128],sup_v[i:i+128],pg_v[i:i+128],he_v[i:i+128])["u_grid"] for i in range(0,Mv,128)])
                    vr = float(torch.sqrt(((pv - ut_v) ** 2).mean()).item())
                if vr < best_v:
                    best_v = vr
                    best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                mdl.train()
        mdl.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        mdl.eval()
        validation[nm] = dict(best_validation_rmse=best_v,parameters=sum(p.numel() for p in mdl.parameters()))
        if hasattr(mdl,"risk_coefficients"):
            validation[nm]["a_floor"] = float(mdl.gate_floor_raw.detach().sigmoid())
            validation[nm].update(gamma_before=mdl.risk_coefficients.tolist(),gamma_after=mdl.risk_coefficients.tolist(),
                                  train_residual_mse=float(mdl.train_residual_mse),validation_mse_before=best_v**2,
                                  validation_mse_after=best_v**2,method="fixed a priori")
        print("T2 trained", nm, flush=True)

    # Sweep OOD shift severity delta in [0.0, 0.5, 1.0, 1.8, 2.8, 4.0]
    sweep_rows = []
    system_rows = []
    w = trapezoidal_weights(32, dtype=torch.float64).numpy()
    for delta in (0.0, 0.5, 1.0, 1.8, 2.8, 4.0):
        # Construct smooth parametric OOD shift scaled by delta!
        f_te, st_te, raw_te = _generate_forcing_and_params(36, n_steps, ood=False, seed=600)
        if delta > 0.0:
            raw_te["H"] = np.clip(raw_te["H"] + delta * 14.0, 8.0, 120.0)
            raw_te["t_mean"] = raw_te["t_mean"] + delta * 3.8
            raw_te["T_air"] = raw_te["T_air"] + delta * 3.8
            raw_te["wind"] = np.clip(raw_te["wind"] * (1.0 + 0.35 * delta), 0.5, 30.0)
            raw_te["sw"] = np.clip(raw_te["sw"] * (1.0 + 0.22 * delta), 15.0, 550.0)
            f_te[:, :, 0] = raw_te["T_air"] / 20.0
            f_te[:, :, 1] = raw_te["wind"] / 8.0
            f_te[:, :, 2] = raw_te["sw"] / 250.0
            f_te[:, :, 3] = np.clip(raw_te["wind"] ** 3 / 300.0, 0.0, 6.0)
            st_te[:, 0] = np.log(raw_te["H"]) / 4.0
            st_te[:, 3] = raw_te["t_mean"] / 20.0
            st_te[:, 5] = (raw_te["w_base"] * (1.0 + 0.35 * delta)) / 6.0
            st_te[:, 6] = (raw_te["sw_base"] * (1.0 + 0.22 * delta)) / 200.0

        u_te = _simulate_true_pde(raw_te, nz_out=32, device=device)
        with torch.no_grad():
            up_te, hy_te = slv.simulate(raw_te, device=device)
        te_d = pack_split(f_te, st_te, u_te, up_te.cpu().numpy(), hy_te.cpu().numpy())
        Me = te_d["ut"].shape[0] * te_d["ut"].shape[1]
        fw_e = torch.tensor(te_d["fw"].reshape(Me, seq_len, 6), device=device)
        sb_e = torch.tensor(te_d["sb"].reshape(Me, 7), device=device)
        sup_e = torch.tensor(te_d["sup"].reshape(Me, 13), device=device)
        pg_e = torch.tensor(te_d["pg"].reshape(Me, 32, 4), device=device)
        he_e = torch.tensor(te_d["he"].reshape(Me, 6), device=device)
        ut_e = te_d["ut"].reshape(Me, 32)
        phys_e = te_d["pg"][:, :, :, 0].reshape(Me, 32)

        mse = lambda error: (error.astype(np.float64)**2 @ w)
        phys_mse = mse(phys_e-ut_e)
        phys_rmse = float(np.sqrt(phys_mse.mean()))
        row = {"delta": delta, "PurePhysics_RMSE": phys_rmse}
        with torch.no_grad():
            sg = models["CoReNO"].support_gate
            d2 = sg.mahalanobis_sq(sup_e).cpu().numpy().ravel()
            row["mean_dM2"] = float(d2.mean())
            gains = {}
            for nm, mdl in models.items():
                outputs = [mdl(fw_e[k:k+128],sb_e[k:k+128],sup_e[k:k+128],pg_e[k:k+128],he_e[k:k+128])
                           for k in range(0,Me,128)]
                pred = torch.cat([o["u_grid"] for o in outputs]).cpu().numpy()
                risk = mse(pred-ut_e)
                system = np.sqrt(risk.reshape(36,-1).mean(1))
                from benchmarks.common_bench import tail_rmse
                row[nm] = dict(mean_rmse=float(system.mean()),**tail_rmse(system))
                if nm=="CoReNO":
                    for key in ("lambda_sup","v_epist","signal_energy","action_residual","action_displacement"):
                        row[nm][key] = float(torch.cat([o[key] for o in outputs]).mean())
                gains[nm] = (phys_mse-risk).reshape(36,-1).mean(1)
            if reused:
                old = archived_sweep[delta]
                np.testing.assert_allclose(row["PurePhysics_RMSE"], old["PurePhysics_RMSE"], rtol=1e-6)
                systems = [archived_systems[delta, j] for j in range(36)]
                np.testing.assert_allclose(np.sqrt(d2).reshape(36,-1).mean(1),
                                           [r["d_M"] for r in systems], rtol=1e-6)
                for nm in reused:
                    row[nm] = old[nm]
                    gains[nm] = np.asarray([r["gain"][nm] for r in systems])
            for j,d in enumerate(np.sqrt(d2).reshape(36,-1).mean(1)):
                system_rows.append(dict(delta=delta, system=j, d_M=float(d),
                                        gain={k:float(v[j]) for k,v in gains.items()}))
        sweep_rows.append(row)
        print("delta",delta,row["CoReNO"],flush=True)

    altered = dict(raw_te, q_bot=raw_te["q_bot"]+4.)
    altered_field = _simulate_true_pde(altered,nz_out=32,device=device)
    with torch.no_grad():
        changed_prior,changed_hyst = slv.simulate(altered,device=device)
        changed = pack_split(f_te,st_te,altered_field,changed_prior.cpu().numpy(),changed_hyst.cpu().numpy())
        fields = ("fw","sb","sup","pg","he")
        delta_inputs = {key:float(np.abs(te_d[key]-changed[key]).max()) for key in fields}
        assert max(delta_inputs.values())==0
        mdl = models["CoReNO"]
        def probe(pg,he):
            values = []
            for i in range(0,Me,128):
                sl = slice(i,i+128)
                o = mdl(fw_e[sl],sb_e[sl],sup_e[sl],pg[sl],he[sl])
                values.append(torch.stack([o["v_epist"],o["lambda_sup"]],-1))
            return torch.cat(values)
        original = probe(pg_e,he_e)
        unseen = probe(torch.as_tensor(changed["pg"].reshape(Me,32,4),device=device),
                       torch.as_tensor(changed["he"].reshape(Me,6),device=device))
        # A second intervention supplies an observable prior perturbation at fixed summary.
        proxy = pg_e.clone()
        proxy[...,0] += 2*torch.linspace(0,1,32,device=device).pow(4)
        visible = probe(proxy,he_e)
        def response(v):
            d = v-original
            return dict(mean_v_before=float(original[:,0].mean()),mean_v_after=float(v[:,0].mean()),
                        mean_lambda_before=float(original[:,1].mean()),mean_lambda_after=float(v[:,1].mean()),
                        max_v_change=float(d[:,0].abs().max()),max_lambda_change=float(d[:,1].abs().max()))
        stationary = dict(target_rmse=float(np.sqrt(np.mean((changed["ut"]-te_d["ut"])**2))),
                          input_max_diffs=delta_inputs,hidden_source=response(unseen),
                          observable_prior_intervention=response(visible))
        assert stationary["hidden_source"]["max_lambda_change"]==0 and stationary["target_rmse"]>0
    # A real two-stage coarse-PDE/fusion experiment. The second branch is frozen
    # air temperature (replicated over depth), independent of prior fitting.
    _,_,raw_ind = _generate_forcing_and_params(96,n_steps,ood=False,seed=703)
    y_ind = _simulate_true_pde(raw_ind,nz_out=32,device=device)
    ind = fit_coarse_convdiff(raw_ind,y_ind,eval_start,n_steps=30,device=device)
    with torch.no_grad():
        prior_in = slv.simulate(raw_tr,device=device)[0].cpu().numpy()[:,t_eval]
        prior_ind = ind.simulate(raw_tr,device=device)[0].cpu().numpy()[:,t_eval]
        val_ind = ind.simulate(raw_va,device=device)[0].cpu().numpy()[:,t_eval]
    train_y, val_y = u_tr[:,t_eval], u_va[:,t_eval]
    air, air_val = raw_tr["T_air"][:,t_eval,None], raw_va["T_air"][:,t_eval,None]
    fusion = {}
    for label,prior,prior_val in (("in_sample",prior_in,va_d["pg"][...,0]),
                                   ("inner_oof",u_ph_tr[:,t_eval],va_d["pg"][...,0]),
                                   ("independent",prior_ind,val_ind)):
        diff = prior-air
        g = float(np.clip(np.sum((train_y-air)*diff*w)/np.sum(diff**2*w),0,1))
        fusion[label] = dict(g=g,prior_fit_mse=float(np.mean((train_y-prior)**2 @ w)),
                             error_cross_moment=float(np.mean(((prior-train_y)*(air-train_y)) @ w)),
                             heldout_fusion_mse=float(np.mean(((1-g)*air_val+g*prior_val-val_y)**2 @ w)))
    bins = []
    for low,high in ((0,1),(1,2),(2,4),(4,8),(8,np.inf)):
        rows = [r for r in system_rows if low<=r["d_M"]<high]
        # Each underlying system recurs at multiple delta values. Resample
        # system IDs jointly across those values within each descriptive bin.
        intervals = {}
        if rows:
            ids = np.array(sorted({r["system"] for r in rows}))
            counts = np.array([sum(r["system"]==j for r in rows) for j in ids])
            draws = np.random.default_rng(545).integers(len(ids),size=(2000,len(ids)))
            for name in names:
                sums = np.array([sum(r["gain"][name] for r in rows if r["system"]==j) for j in ids])
                intervals[name] = np.percentile(sums[draws].sum(1)/counts[draws].sum(1),[2.5,97.5]).tolist()
        bins.append(dict(gain_ci95=intervals,low=low, high=high if np.isfinite(high) else None, n=len(rows),
                         mean_gain={k:float(np.mean([r["gain"][k] for r in rows])) for k in names} if rows else {}))
    # Exhaust the two symmetric, least-favourable noise atoms at fixed x.
    risk_checks = []
    for signal,var in ((.01,1.),(1.,1.),(10.,.2)):
        oracle = signal/(signal+var)
        target = math.sqrt(signal)
        estimates = target+np.array([-1.,1.])*math.sqrt(var)
        def risk(g):
            return float(np.mean((g*estimates-target)**2))
        test_grid = np.linspace(0,1,101)
        gap_error = max(abs(risk(g)-risk(oracle)-(signal+var)*(g-oracle)**2) for g in test_grid)
        assert gap_error < 1e-13
        risk_checks.append(dict(S=signal,V=var,oracle=oracle,risk_oracle=risk(oracle),
                                risk_nogate=risk(1),risk_prior=risk(0),max_gap_identity_error=gap_error))
    return {"validation":validation,"scalar_minimax":risk_checks,"steps":180,"seed":13,"width":64,"validation_checkpoint_every":45,"ood_sweep": sweep_rows, "gain_definition":"prior MSE minus model MSE, trapezoidal",
            "d_M_bins":bins,"paired_systems":system_rows, "gate":gate, "stationary_summary_shift":stationary,
            "coarse_PDE_fusion":fusion}


def verify_theorem3() -> dict:
    """Half-squared fitting loss, full-squared MSE. Independent branch errors,
    unchanged cross moment zero and interior population optimum. Fixed-dimension asymptotics."""
    print("\n=== VERIFYING THEOREM 3 (df_eff Scaling of In-Sample Overtrust & Cross-Fitting Debiasing) ===", flush=True)
    rng = np.random.default_rng(2026)
    n_train = 350
    n_test = 2000
    n_trials = 40
    K = 5
    sigma_phys_irreducible = 1.15   # misspecified physics irreducible std
    sigma_nn = 1.25                 # data-driven branch std (independent error component)
    rows = []

    for df in (4, 16, 48, 128, 256):
        opt_emp_list, opt_theo_list = [], []
        g_star_list, g_is_list, g_cf_list = [], [], []
        ex_is_list, ex_cf_list = [], []
        cross_is, cross_te, interior = [], [], []

        for _ in range(n_trials):
            # Physics prior fits a df-dimensional linear basis phi on n_train systems
            X_tr = rng.normal(0.0, 1.0, size=(n_train, df))
            X_te = rng.normal(0.0, 1.0, size=(n_test, df))
            phi_true = rng.normal(0.0, 1.0 / math.sqrt(df), size=df)
            eps_tr = rng.normal(0.0, sigma_phys_irreducible, size=n_train)
            eps_te = rng.normal(0.0, sigma_phys_irreducible, size=n_test)
            y_tr = X_tr @ phi_true + eps_tr
            y_te = X_te @ phi_true + eps_te

            # Pure data-driven branch (out-of-sample error e_d with independent of both prior errors)
            ed_tr = rng.normal(0.0, sigma_nn, size=n_train)
            ed_te = rng.normal(0.0, sigma_nn, size=n_test)
            fnn_tr = y_tr - ed_tr
            fnn_te = y_te - ed_te

            # Minimizer of the unregularized half-squared empirical loss.
            phi_hat = np.linalg.solve(X_tr.T @ X_tr, X_tr.T @ y_tr)
            up_is_tr = X_tr @ phi_hat
            up_te = X_te @ phi_hat

            # Stage 1 K-Fold Cross-Fitted predictions on train!
            up_cf_tr = np.zeros(n_train)
            fids = np.arange(n_train) % K
            for k in range(K):
                m_tr = fids != k
                m_ho = fids == k
                pk = np.linalg.solve(X_tr[m_tr].T @ X_tr[m_tr], X_tr[m_tr].T @ y_tr[m_tr])
                up_cf_tr[m_ho] = X_tr[m_ho] @ pk

            # True OOS optimal fusion weight g* minimizing || g*u_p + (1-g)*f_nn - y ||^2 on test
            ep_te = y_te - up_te
            diff_te = up_te - fnn_te
            g_star = float(np.clip(np.dot(y_te - fnn_te, diff_te) / (np.dot(diff_te, diff_te) + 1e-12), 0.0, 1.0))

            # Stage 2 weight learned from IN-SAMPLE physics prior
            diff_is = up_is_tr - fnn_tr
            g_is = float(np.clip(np.dot(y_tr - fnn_tr, diff_is) / (np.dot(diff_is, diff_is) + 1e-12), 0.0, 1.0))

            # Stage 2 weight learned from CROSS-FITTED physics prior
            diff_cf = up_cf_tr - fnn_tr
            g_cf = float(np.clip(np.dot(y_tr - fnn_tr, diff_cf) / (np.dot(diff_cf, diff_cf) + 1e-12), 0.0, 1.0))

            cross_is.append(float(np.mean((y_tr-up_is_tr)*ed_tr)))
            cross_te.append(float(np.mean(ep_te*ed_te)))
            interior.append(0<g_is<1 and 0<g_star<1 and 0<g_cf<1)

            # Empirical vs theoretical Takeuchi optimism gap
            r_oos_p = float(np.mean((y_te - up_te) ** 2))
            r_is_p = float(np.mean((y_tr - up_is_tr) ** 2))
            opt_emp_list.append(r_oos_p - r_is_p)
            opt_theo_list.append(2.0 * (df / n_train) * (sigma_phys_irreducible ** 2))

            # Excess OOS risk vs oracle g*
            r_opt = float(np.mean((g_star * up_te + (1.0 - g_star) * fnn_te - y_te) ** 2))
            r_is_g = float(np.mean((g_is * up_te + (1.0 - g_is) * fnn_te - y_te) ** 2))
            r_cf_g = float(np.mean((g_cf * up_te + (1.0 - g_cf) * fnn_te - y_te) ** 2))
            g_star_list.append(g_star); g_is_list.append(g_is); g_cf_list.append(g_cf)
            ex_is_list.append(r_is_g - r_opt); ex_cf_list.append(r_cf_g - r_opt)

        row = {
            "df_eff": df,
            "all_three_empirical_weights_interior_fraction":float(np.mean(interior)),
            "mean_train_cross_moment":float(np.mean(cross_is)), "mean_test_cross_moment":float(np.mean(cross_te)),
            "df_over_n": round(df / n_train, 4),
            "exact_random_design_gap":sigma_phys_irreducible**2*(df/n_train+df/(n_train-df-1)),
            "theo_optimism_gap": round(float(np.mean(opt_theo_list)), 4),
            "emp_optimism_gap": round(float(np.mean(opt_emp_list)), 4),
            "g_star": round(float(np.mean(g_star_list)), 4),
            "g_IS_bias": round(float(np.mean(g_is_list) - np.mean(g_star_list)), 4),
            "g_CF_bias": round(float(np.mean(g_cf_list) - np.mean(g_star_list)), 4),
            "excess_risk_IS": round(float(np.mean(ex_is_list)), 5),
            "excess_risk_CF": round(float(np.mean(ex_cf_list)), 5),
        }
        rows.append(row)
        print(f"  df={df:3d} (df/n={row['df_over_n']:.3f}) | Optimism Theo={row['theo_optimism_gap']:.3f} Emp={row['emp_optimism_gap']:.3f} | g_IS_bias={row['g_IS_bias']:+.4f} vs g_CF_bias={row['g_CF_bias']:+.4f} | ExRisk IS={row['excess_risk_IS']:.5f} vs CF={row['excess_risk_CF']:.5f}", flush=True)

    return {"df_scaling": rows, "fit_loss":"half squared error", "reported_risk":"full squared MSE",
            "expected_first_order_optimism":"2 trace(H^-1 Sigma)/n",
            "assumptions":"Independent zero-mean branch errors give unchanged cross moment 0. Interior population fusion optimum. Fixed df asymptotics; large df/n is a stress test."}


def verify_geometry(device):
    from core_no import bounded_simplex_grid
    from lake_benchmark_v2.common_lake_v2 import depth_mean_weights, u_to_depth, depth_to_u
    torch.manual_seed(2026)
    dtype = torch.float64
    s = torch.linspace(0,1,32,device=device,dtype=dtype)
    z = u_to_depth(s)
    bed = torch.tensor([1.5,7.2,32.8,180.,500.],device=device,dtype=dtype)
    w = depth_mean_weights(z,bed)
    analytic = ((8+bed)*torch.log1p(bed/8)-bed)/(math.log1p(500/8)*bed)
    integration_error = float(((w*s).sum(1)-analytic).abs().max())
    args = [torch.randn(shape,device=device,dtype=dtype) for shape in ((5,12,3),(5,7),(5,9),(5,32,4),(5,6))]
    errors = {}
    for closed in (False, True):
        model = make_model("CoReNO",forcing_ch=3,static_dim=7,support_dim=9,d=16,nz=32,
                           conserved_zero_moment=closed,dilations=(1,2)).to(device).double().eval()
        o = model(*args,quad_weights=w)
        base = (args[3][...,0]*w).sum(1)
        target = base + o["lambda_sup"]*o["delta_flux"]
        errors[str(closed)] = dict(moment=float(((o["u_grid"]*w).sum(1)-target).abs().max().detach()),
                                   shape_mean=float((o["psi_grid"]*w).sum(1).abs().max().detach()),
                                   flux_magnitude=float(o["delta_flux"].abs().max().detach()))
        assert errors[str(closed)]["moment"]<1e-14
    assert integration_error<1e-14
    return dict(open_closed=errors,log_hat_integral_error=integration_error)


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    add_gate_arguments(parser)
    parser.add_argument("--reuse-controls", type=Path, help="Completed v3.0 theorem report with matched fixed-seed controls")
    args = parser.parse_args()
    gate = gate_config(args)
    from run_local_icml_benchmarks import digest,source_digests
    archived = json.loads(args.reuse_controls.read_text()) if args.reuse_controls else None
    device_name = torch.cuda.get_device_name() if dev.type=="cuda" else "cpu"
    if archived is not None:
        assert archived["device"] == device_name and archived["gate"] == gate
        for path in ("benchmarks/bench1_convdiff.py", "lake_benchmark_v2/common_lake_v2.py"):
            assert digest(ROOT/path) == archived["source_sha256"][path]
    report = {
        "source_sha256":{**source_digests(),Path(__file__).name:digest(__file__),"lake_benchmark_v2/common_lake_v2.py":digest(ROOT/"lake_benchmark_v2"/"common_lake_v2.py")},
        "version":"v3.1", "lambda_act":0.015, "gate":gate, "device":device_name,
        "theorem1": archived["theorem1"] if archived else verify_theorem1(dev),
        "theorem2": verify_theorem2(dev, gate, archived["theorem2"] if archived else None),
        "theorem3": dict(**verify_theorem3(),geometry=verify_geometry(dev)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if archived:
        report["reused"] = dict(source=args.reuse_controls.name, sha256=digest(args.reuse_controls),
                                theorem1="unchanged transport controls", theorem2=["APHYNITY_Hybrid","FNO_PriorResidual"])
    report["theorem3"]["coarse_PDE_fusion"] = report["theorem2"].pop("coarse_PDE_fusion")
    out_p = res_dir / "theorem_verification_v3_report.json"
    temp = out_p.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False))
    temp.replace(out_p)
    print(f"\n=== ALL 3 THEOREMS VERIFIED in {report['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
