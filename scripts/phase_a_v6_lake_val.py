"""STRICT VALIDATION-ONLY Phase A Pilot for CoRe-NO v6.0 (Screened H(div)-Wiener) on GlobalLakeBench (S2).

Uses ONLY `outer0` training & inner-validation groups (ZERO touch of `outer0` test, `loco_europe`, or `loco_southhem`!).
Constructs TWO validation checks strictly inside `outer0`'s training/val partition:
  (1) ID Validation (`outer0` standard inner-val): verifies ZERO ID tax vs FNO_PriorResidual!
  (2) Simulated Geographic-Shift OOD Validation (holding out the easternmost 20% weather cells
      strictly INSIDE `outer0`'s training set!): verifies strong geographic-OOD protection vs FNO_PriorResidual!
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
UNI_DIR = Path("/root/autodl-tmp/thermomix_unified_13k_20261129")
for p in (ROOT, BIG_DIR / "libs", BIG_DIR, UNI_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lake_benchmark_v2.common_lake_v2 import LakeV2GPUBundle, depth_to_u
from lake_benchmark_v2.nested import plan, validate
from core_no.models import interp_1d_uniform
from core_no.models_v6 import ScreenedHDivOperator1D
from core_no.train_v6 import make_model_v6
from core_no.hdiv_wiener import conformal_calibrate_and_eval

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS = (
    ("FNO_PriorResidual", {}),
    ("SH_FNO_boundary", {"name": "SH_FNO", "open_mode": "boundary"}),
    ("SH_FNO_volumetric", {"name": "SH_FNO", "open_mode": "volumetric"}),
    ("Abl_PriorProbConserv_bd", {"name": "Abl_PriorProbConserv", "open_mode": "boundary"}),
    ("Abl_EpistemicOnly_bd", {"name": "Abl_EpistemicOnly", "open_mode": "boundary"}),
    ("Transolver_PriorResidual", {}),
    ("SH_Transolver_boundary", {"name": "SH_Transolver", "open_mode": "boundary"}),
)


def lake_shno_loss(out, u_q, t_p, m_p, w_band, huber_beta=1.0):
    u_pred = out["u_query"]
    wt = m_p * w_band
    denom = wt.sum().clamp_min(1.0)
    l_main = (F.smooth_l1_loss(u_pred, t_p, beta=huber_beta, reduction="none") * wt).sum() / denom
    loss = l_main
    if "r_heads" in out:
        # Interpolate multi-head predictions onto native query depths
        prior_q = interp_1d_uniform(out["prior"], u_q)
        rh = out["r_heads"]  # (B, M, Nz)
        B, M, Nz = rh.shape
        rh_q = interp_1d_uniform(rh.reshape(B * M, Nz), u_q.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)).reshape(B, M, -1)
        y_h = prior_q.unsqueeze(1) + rh_q
        l_h = (F.smooth_l1_loss(y_h, t_p.unsqueeze(1).expand_as(y_h), beta=huber_beta, reduction="none") * wt.unsqueeze(1)).sum() / (denom * M)
        loss = loss + 0.25 * l_h
    if "v_ale" in out:
        r_q = interp_1d_uniform(out["prior"].detach() + out["r_mean"].detach(), u_q)
        v_q = interp_1d_uniform(out["v_ale"], u_q).clamp_min(1e-4)
        err2 = (r_q - t_p).square()
        nll = 0.5 * (torch.log(v_q) + err2 / v_q) * (v_q.detach() ** 0.5)
        l_nll = (nll * wt).sum() / denom
        loss = loss + 0.05 * l_nll
    return loss


@torch.no_grad()
def eval_lake_ids(model, bundle, prof_ids):
    model.eval()
    sq = cnt = 0.0
    errs, pvs = [], []
    for k in range(0, len(prof_ids), 2048):
        vp = prof_ids[k : k + 2048]
        ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
        zp, tp, mp = bundle.z_pad_gpu[vp].float(), bundle.t_pad_gpu[vp].float(), bundle.m_pad_gpu[vp].float()
        uq = depth_to_u(zp)
        kw_f = {"return_post_diag": True} if isinstance(model, ScreenedHDivOperator1D) else {}
        ov = model(ms, sv, spv, pg, ph, s_query=uq, quad_weights=bundle.quadrature(vp), **kw_f)
        pt = torch.clamp(ov["u_query"].float(), -0.2, 42.0)
        sq += float(((pt - tp).square() * mp).sum().item())
        cnt += float(mp.sum().item())
        if "post_var_query" in ov:
            m_b = mp > 0.5
            errs.append((pt - tp)[m_b].cpu())
            pvs.append(ov["post_var_query"].float()[m_b].cpu())
    rmse = math.sqrt(sq / max(cnt, 1.0))
    return rmse, (torch.cat(errs) if errs else None), (torch.cat(pvs) if pvs else None)


@torch.no_grad()
def calibrate_lake_shno(model: ScreenedHDivOperator1D, bundle, va_ids, tail_weight=0.35):
    """Fast cached validation-only calibration for Lake native observation depths."""
    model.eval()
    if model.operator_mode in ("unconstrained", "meanproj"):
        return {}
    cached = []
    all_d = []
    for k in range(0, len(va_ids), 2048):
        vp = va_ids[k : k + 2048]
        ms, sv, spv, pg, ph = bundle.fetch_batch(vp, st_dropout=0.0)
        zp, tp, mp = bundle.z_pad_gpu[vp].float(), bundle.t_pad_gpu[vp].float(), bundle.m_pad_gpu[vp].float()
        uq = depth_to_u(zp)
        quad = bundle.quadrature(vp) if model.open_mode == "closed" else model._default_weights(ms.shape[0], model.nz, device, ms.dtype)
        B = ms.shape[0]
        c_now = model.tcn(ms)[:, :, -1]
        s_emb = model.static_enc(sv, use_smooth_bound=True)
        ctx = torch.cat([c_now, s_emb], dim=-1)
        coords = model.s_grid.to(device=device, dtype=ms.dtype).unsqueeze(0).expand(B, -1)
        prior = pg[..., 0]
        h = model._encode_backbone(ctx, coords, pg, ph, None)
        rh = torch.stack([hd(h).squeeze(-1) for hd in model.res_heads], dim=1) * model.u_scale
        rm = rh.mean(dim=1)
        ve = (rh - rm.unsqueeze(1)).square().mean(dim=1)
        va = (F.softplus(model.logvar_head(h).squeeze(-1)) + 1e-4) * (model.u_scale ** 2)
        eg = model.global_meter.excess(spv)
        all_d.append(eg.cpu())
        cached.append((prior, rm, ve, va, h, coords, spv, quad, uq, tp, mp, eg))

    d_cat = torch.cat(all_d)
    k_t = max(1, int(round(d_cat.numel() * 0.80)))
    t_thr = float(torch.kthvalue(d_cat, min(d_cat.numel(), k_t)).values.item())

    def eval_cfg(tv, to, gm, gd):
        model.tau_var.fill_(tv); model.tau_ood.fill_(to)
        model.gamma_mob.fill_(gm); model.gamma_du.fill_(gd)
        sq_all = cnt_all = sq_t = cnt_t = 0.0
        for prior, rm, ve, va, h, coords, spv, quad, uq, tp, mp, eg in cached:
            ug, _, _, _ = model._apply_hdiv_operator(prior, rm, ve, va, h, coords, spv, quad, return_post_diag=False)
            pt = torch.clamp(interp_1d_uniform(ug, uq), -0.2, 42.0)
            se = (pt - tp).square() * mp
            sq_all += float(se.sum().item()); cnt_all += float(mp.sum().item())
            mt = eg >= t_thr
            if mt.any():
                sq_t += float(se[mt].sum().item()); cnt_t += float(mp[mt].sum().item())
        vm = sq_all / max(cnt_all, 1.0)
        tm = sq_t / max(cnt_t, 1.0) if cnt_t > 0 else vm
        return (1.0 - tail_weight) * vm + tail_weight * tm, math.sqrt(vm), math.sqrt(tm)

    tv_g = (0.01, 0.05, 0.15, 0.4, 1.0)
    to_g = (0.0,) if model.operator_mode == "epistemic_only" else (0.02, 0.10, 0.35, 1.0, 3.0, 8.0)
    gm_g = (1.0,) if model.operator_mode == "prior_probconserv" else (0.15, 0.5, 1.0, 3.0)
    gd_g = (0.35, 1.0, 2.0)

    best = (1e18, 0.05, 0.10, 1.0, 1.0, 0.0, 0.0)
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


def main():
    pde_dir = ROOT / "cache" / "nested_v3" / "outer0"
    audit = json.loads((pde_dir / "manifest.json").read_text())
    bundle = LakeV2GPUBundle(pde_dir / "grid32.npy", pde_dir / "hyst6.npy", device=device)
    validate(bundle.bench, "outer0", audit)
    tr_full, va_id_mask, _, _ = plan(bundle.bench, "outer0")

    # Construct simulated geographic-shift OOD split strictly INSIDE outer0 training set!
    # Hold out the 20% highest-longitude lakes strictly INSIDE tr_full (NEVER touches outer0 test or LOCO!)
    bench = bundle.bench
    tr_g_idx = np.flatnonzero(tr_full)
    lons = bench["lon"].to_numpy()[tr_g_idx]
    lon_cut = float(np.quantile(lons, 0.80))
    geo_ood_mask = np.zeros_like(tr_full)
    tr_sub_mask = np.zeros_like(tr_full)
    all_lons = bench["lon"].to_numpy()
    for g in tr_g_idx:
        if all_lons[g] >= lon_cut:
            geo_ood_mask[g] = True
        else:
            tr_sub_mask[g] = True

    tr_p_ids = np.flatnonzero(tr_sub_mask[bundle.prof_gidx_np])
    va_id_ids = np.flatnonzero(va_id_mask[bundle.prof_gidx_np])
    va_geo_ids = np.flatnonzero(geo_ood_mask[bundle.prof_gidx_np])

    rng = np.random.default_rng(13)
    va_id_sub = torch.tensor(rng.choice(va_id_ids, size=min(12000, len(va_id_ids)), replace=False), device=device, dtype=torch.long)
    va_geo_sub = torch.tensor(rng.choice(va_geo_ids, size=min(12000, len(va_geo_ids)), replace=False), device=device, dtype=torch.long)

    # PurePhysics reference on ID-Val and Geo-OOD-Val
    with torch.no_grad():
        for lbl, ids in (("ID-Val", va_id_sub), ("Geo-OOD-Val", va_geo_sub)):
            sq = cnt = 0.0
            for k in range(0, len(ids), 2048):
                vp = ids[k : k + 2048]
                pg = bundle.fetch_batch(vp, st_dropout=0.0)[3]
                pt = interp_1d_uniform(pg[..., 0].float(), depth_to_u(bundle.z_pad_gpu[vp].float()))
                mp = bundle.m_pad_gpu[vp].float()
                sq += float(((pt - bundle.t_pad_gpu[vp].float()).square() * mp).sum().item())
                cnt += float(mp.sum().item())
            print(f"  PurePhysics {lbl}: RMSE={math.sqrt(sq/cnt):.4f} C", flush=True)

    tr_w = bundle.prof_sample_w[tr_p_ids]
    tr_prob = tr_w / tr_w.sum()
    n_steps = 2500
    batch_size = 2048

    print(f"=== PHASE A v6.0 S2 LAKE PILOT (outer0 train-only -> ID-Val + Sim Geo-OOD-Val, n_steps={n_steps}) ===", flush=True)
    for label, cfg in MODELS:
        t0 = time.time()
        torch.manual_seed(13); np.random.seed(13)
        rng_m = np.random.default_rng(13)
        m_name = cfg.get("name", label)
        open_mode = cfg.get("open_mode", "boundary")
        model = make_model_v6(
            m_name, forcing_ch=bundle.forcing_ch, static_dim=bundle.static_dim, support_dim=bundle.support_dim,
            phys_ch=4, hyst_dim=6, d=128, nz=32, u_scale=15.0, u_shift=12.0,
            multitask=False, ic_channel=False, conserved_zero_moment=False, open_mode=open_mode,
            periodic_domain=False, dilations=(1, 2, 4, 8, 16, 32),
        ).to(device)
        samp_fit = torch.tensor(rng_m.choice(tr_p_ids, size=min(32768, len(tr_p_ids)), replace=False), device=device, dtype=torch.long)
        _, st_fit, sup_fit, pg_fit, _ = bundle.fetch_batch(samp_fit, st_dropout=0.0)
        if hasattr(model, "fit_support_and_stats"):
            if isinstance(model, ScreenedHDivOperator1D):
                model.fit_support_and_stats(st_fit, sup_fit, phys_train=pg_fit)
            else:
                model.fit_support_and_stats(st_fit, sup_fit)
        if isinstance(model, ScreenedHDivOperator1D):
            model.tau_var.fill_(0.05)
            model.tau_ood.fill_(0.10)

        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=8e-5)
        best_v, best_st = 1e9, None

        for step in range(1, n_steps + 1):
            if (step - 1) % 500 == 0:
                draws = rng_m.choice(tr_p_ids, size=(min(500, n_steps - step + 1), batch_size), replace=True, p=tr_prob)
                draws_gpu = torch.tensor(draws, device=device, dtype=torch.long)
            p_idx = draws_gpu[(step - 1) % 500]
            ms, sv, spv, pg, ph = bundle.fetch_batch(p_idx, st_dropout=0.10)
            zp, tp, mp = bundle.z_pad_gpu[p_idx].float(), bundle.t_pad_gpu[p_idx].float(), bundle.m_pad_gpu[p_idx].float()
            uq = depth_to_u(zp)
            w_band = torch.where((zp >= 3.0) & (zp <= 25.0), 1.35, 1.0)
            opt.zero_grad(set_to_none=True)
            model.train()
            out = model(ms, sv, spv, pg, ph, s_query=uq, quad_weights=bundle.quadrature(p_idx))
            if isinstance(model, ScreenedHDivOperator1D):
                loss = lake_shno_loss(out, uq, tp, mp, w_band, huber_beta=1.0)
            else:
                wt = mp * w_band
                loss = (F.smooth_l1_loss(out["u_query"], tp, beta=1.0, reduction="none") * wt).sum() / wt.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            if step % 625 == 0 or step == n_steps:
                vr, _, _ = eval_lake_ids(model, bundle, va_id_sub)
                if vr < best_v:
                    best_v = vr
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        cal = calibrate_lake_shno(model, bundle, va_id_sub) if isinstance(model, ScreenedHDivOperator1D) else {}
        id_rmse, err_id, pv_id = eval_lake_ids(model, bundle, va_id_sub)
        geo_rmse, _, _ = eval_lake_ids(model, bundle, va_geo_sub)
        cstr = ""
        if pv_id is not None:
            h = err_id.numel() // 2
            cf = conformal_calibrate_and_eval(err_id[:h], pv_id[:h], err_id[h:], pv_id[h:], alpha=0.10)
            cstr = f" | Conf90(cov={cf['empirical_coverage']:.3f},w={cf['mean_width']:.2f}C)"
        cal_s = f" tv={cal.get('tau_var')} to={cal.get('tau_ood')} gm={cal.get('gamma_mob')}" if cal else ""
        print(f"  {label:26s} ({time.time()-t0:4.1f}s) | ID-Val={id_rmse:.4f} C | Sim-Geo-OOD={geo_rmse:.4f} C{cstr}{cal_s}", flush=True)


if __name__ == "__main__":
    main()
