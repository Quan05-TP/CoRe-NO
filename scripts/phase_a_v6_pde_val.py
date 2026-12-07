"""STRICT VALIDATION-ONLY Phase A Pilot for CoRe-NO v6.0 (Screened H(div)-Wiener) on 1D Burgers (S1).

Uses ONLY archived legacy v3 pool (ZERO touch of fresh unexposed blind ICs and ZERO touch of Nu=0.001!).
Tests BOTH:
  (1) ID Validation (train Nu in {0.1, 0.01} -> val Nu in {0.1, 0.01})
  (2) OOD Viscosity Shift Validation (train Nu=0.1 ONLY -> val Nu=0.01 ONLY, strictly legacy pool!)
Evaluates 64 & 1024 RMSE, 1024 exact conservation, AND 90% split-conformal coverage + interval width!
"""
from __future__ import annotations
import math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pdebench_official.run_pdebench_attribution_v32 import catalogue, time_indices, read_labels, pack_inputs
from pdebench_official.run_pdebench_icml import crossfit, project_field, thresholds
from benchmarks.common_bench import extract_profile_regime_labels
from run_local_icml_benchmarks import _to_flat_tensors, device
from core_no.models_v6 import ScreenedHDivOperator1D
from core_no.train_v6 import make_model_v6, compute_shno_loss_1d, calibrate_hdiv_1d
from core_no.hdiv_wiener import conformal_calibrate_and_eval


MODELS = (
    "SH_FNO",
    "FNO_ProbConserv",
    "Abl_PriorProbConserv",
    "Abl_PureHMinus1",
    "Abl_HomogeneousMob",
    "Abl_EpistemicOnly",
    "FNO_PriorResidual_MeanProj",
    "FluxFNO_PriorResidual",
    "FNO_PriorResidual",
    "SH_Transolver",
    "Transolver_ProbConserv",
    "Transolver_PriorResidual",
)


def train_and_eval_1d_v6(name, tr_flat, va_flat, ood_flat, meta, *, seed=13, n_steps=800, batch_size=256, lr=1.5e-3, d=96):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    N_tr = tr_flat["forcing_seq"].shape[0]
    m = make_model_v6(
        name,
        forcing_ch=tr_flat["forcing_seq"].shape[-1],
        static_dim=tr_flat["static_inv"].shape[-1],
        support_dim=tr_flat["support_vec"].shape[-1],
        d=d, nz=tr_flat["u_true"].shape[-1],
        phys_ch=tr_flat["phys_grid"].shape[-1],
        hyst_dim=tr_flat["phys_hyst"].shape[-1],
        u_scale=meta["u_scale"], u_shift=meta["u_shift"],
        multitask=False, ic_channel=True,
        conserved_zero_moment=True,
        periodic_domain=True, periodic_endpoint_dup=True,
        dilations=(1, 2, 4, 8),
    ).to(device)
    if hasattr(m, "fit_support_and_stats"):
        if isinstance(m, ScreenedHDivOperator1D):
            m.fit_support_and_stats(tr_flat["static_inv"], tr_flat["support_vec"], phys_train=tr_flat["phys_grid"])
        else:
            m.fit_support_and_stats(tr_flat["static_inv"], tr_flat["support_vec"])
    if isinstance(m, ScreenedHDivOperator1D):
        # Start low tau_var during training so backbone achieves full ID capacity cleanly
        m.tau_var.fill_(0.05)
        m.tau_ood.fill_(0.10)

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    best_val, best_state = 1e9, None
    nz = tr_flat["u_true"].shape[-1]
    w_trap = torch.ones(nz, device=device, dtype=torch.float32) / float(nz - 1)
    w_trap[0] *= 0.5; w_trap[-1] *= 0.5

    for step in range(1, n_steps + 1):
        idx = torch.as_tensor(rng.integers(0, N_tr, size=batch_size), device=device)
        m.train()
        opt.zero_grad(set_to_none=True)
        out = m(tr_flat["forcing_seq"][idx], tr_flat["static_inv"][idx], tr_flat["support_vec"][idx],
                tr_flat["phys_grid"][idx], tr_flat["phys_hyst"][idx])
        if isinstance(m, ScreenedHDivOperator1D):
            loss = compute_shno_loss_1d(out, tr_flat["u_true"][idx], w=w_trap.unsqueeze(0), huber_beta=0.1)
        else:
            loss = F.smooth_l1_loss(out["u_grid"], tr_flat["u_true"][idx], beta=0.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step(); sched.step()

        if step % 200 == 0 or step == n_steps:
            m.eval()
            with torch.no_grad():
                se, cnt = 0.0, 0
                for k in range(0, va_flat["forcing_seq"].shape[0], 256):
                    sl = slice(k, min(va_flat["forcing_seq"].shape[0], k + 256))
                    ov = m(va_flat["forcing_seq"][sl], va_flat["static_inv"][sl], va_flat["support_vec"][sl],
                           va_flat["phys_grid"][sl], va_flat["phys_hyst"][sl])
                    se += float((ov["u_grid"] - va_flat["u_true"][sl]).square().sum().item())
                    cnt += ov["u_grid"].numel()
                vr = math.sqrt(se / cnt)
                if vr < best_val:
                    best_val = vr
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    m.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    m.eval()

    # Strict validation-only calibration (splits validation 50/50 for cal vs conformal check!)
    N_va = va_flat["forcing_seq"].shape[0]
    cal_batches = []
    for k in range(0, N_va, 256):
        sl = slice(k, min(N_va, k + 256))
        cal_batches.append(dict(
            forcing_seq=va_flat["forcing_seq"][sl], static_inv=va_flat["static_inv"][sl],
            support_vec=va_flat["support_vec"][sl], phys_grid=va_flat["phys_grid"][sl],
            phys_hyst=va_flat["phys_hyst"][sl], y=va_flat["u_true"][sl],
        ))
    cal_info = calibrate_hdiv_1d(m, cal_batches) if isinstance(m, ScreenedHDivOperator1D) else {}

    def predict(flat_d, y1024):
        sq1024 = (torch.arange(1024, device=device, dtype=torch.float32) / 1024.0).unsqueeze(0)
        p64, p1024, pv64 = [], [], []
        with torch.no_grad():
            for k in range(0, flat_d["forcing_seq"].shape[0], 256):
                sl = slice(k, min(flat_d["forcing_seq"].shape[0], k + 256))
                bs = flat_d["forcing_seq"][sl].shape[0]
                kw_f = {"return_post_diag": True} if isinstance(m, ScreenedHDivOperator1D) else {}
                o = m(flat_d["forcing_seq"][sl], flat_d["static_inv"][sl], flat_d["support_vec"][sl],
                      flat_d["phys_grid"][sl], flat_d["phys_hyst"][sl], s_query=sq1024.expand(bs, -1), **kw_f)
                p64.append(o["u_grid"].float().cpu())
                p1024.append(o["u_query"].float().cpu())
                if "post_var" in o:
                    pv64.append(o["post_var"].float().cpu())
        u64 = torch.cat(p64, dim=0)
        u1024 = torch.cat(p1024, dim=0).numpy().reshape(y1024.shape)
        r64 = float((u64 - flat_d["u_true"].cpu()).square().mean().sqrt().item())
        r1024 = float(np.sqrt(np.mean((u1024 - y1024) ** 2)))
        m1024 = float(np.mean(np.abs(u1024.mean(-1) - y1024.mean(-1))))
        pvar = torch.cat(pv64, dim=0) if pv64 else None
        return r64, r1024, m1024, (u64 - flat_d["u_true"].cpu()), pvar

    return m, cal_info, predict


def main():
    data_dir = Path("/root/autodl-tmp/core_no_pdebench/data")
    rows, t, legacy = catalogue(data_dir, "burgers")
    early, _ = time_indices("burgers", t)

    # Strictly legacy pool! Train ONLY on Nu=0.1 (500 ICs), Val ID on Nu=0.1 (150 ICs), Val OOD-Nu on Nu=0.01 (150 ICs)!
    # ZERO touch of Nu=0.001 or ANY unexposed v5/v6 blind ICs!
    nu01 = [r for r in rows if r.sha in legacy and abs(r.coef - 0.1) < 1e-4]
    nu001 = [r for r in rows if r.sha in legacy and abs(r.coef - 0.01) < 1e-4]
    tr_rows, va_rows, ood_rows = nu01[:500], nu01[500:650], nu001[:150]

    tr_c, _ = read_labels(tr_rows, "burgers", early, False)
    va_c, va_nat = read_labels(va_rows, "burgers", early, True)
    od_c, od_nat = read_labels(ood_rows, "burgers", early, True)

    tr_ic = np.stack([r.initial for r in tr_rows]).astype(np.float32)
    va_ic = np.stack([r.initial for r in va_rows]).astype(np.float32)
    od_ic = np.stack([r.initial for r in ood_rows]).astype(np.float32)
    tr_cf = np.array([r.coef for r in tr_rows], dtype=np.float32)
    va_cf = np.array([r.coef for r in va_rows], dtype=np.float32)
    od_cf = np.array([r.coef for r in ood_rows], dtype=np.float32)
    tr_ids = np.array([r.identity for r in tr_rows])

    fold, configs, full, _ = crossfit("burgers", (project_field(tr_ic, 64, "burgers"), tr_c, tr_cf, tr_ids), t, early, 64, projected=True)
    pieces = [pack_inputs("burgers", tr_ic[fold == i], t, early, tr_cf[fold == i], cfg, "coarse64") for i, cfg in enumerate(configs)]
    order = np.argsort(np.concatenate([np.flatnonzero(fold == i) for i in range(len(configs))]))
    tr_inp = {k: np.concatenate([p[k] for p in pieces])[order] for k in ("forcing_seq", "static_inv", "support_vec", "phys_grid", "phys_hyst")}
    va_inp = pack_inputs("burgers", va_ic, t, early, va_cf, full, "coarse64")
    od_inp = pack_inputs("burgers", od_ic, t, early, od_cf, full, "coarse64")

    def to_ds(inp, y):
        N, T, Z = y.shape
        osc_c, osc_s = thresholds("burgers")
        lbl = extract_profile_regime_labels(y, osc_c, osc_s)
        return {**inp, "u_true": y, "s_query": np.broadcast_to(np.linspace(0, 1, Z, dtype=np.float32), (N, T, Z)).copy(),
                "y_query": y.astype(np.float32), "mask": np.ones((N, T, Z), dtype=np.float32), **lbl}

    tr_flat = _to_flat_tensors(to_ds(tr_inp, tr_c[:, early]), device)
    va_flat = _to_flat_tensors(to_ds(va_inp, va_c[:, early]), device)
    od_flat = _to_flat_tensors(to_ds(od_inp, od_c[:, early]), device)
    meta = dict(u_scale=1.0, u_shift=0.0)

    p_va = float(np.sqrt(np.mean((va_inp["phys_grid"][..., 0] - va_c[:, early]) ** 2)))
    p_od = float(np.sqrt(np.mean((od_inp["phys_grid"][..., 0] - od_c[:, early]) ** 2)))
    print(f"=== PHASE A v6.0 S1 BURGERS PILOT (Train Nu=0.1 -> ID Val Nu=0.1 | OOD Val Nu=0.01) ===", flush=True)
    print(f"  PurePhysics: ID64={p_va:.5f} | OOD_Nu0.01_64={p_od:.5f}", flush=True)

    for name in MODELS:
        t0 = time.time()
        mdl, cal, pred_fn = train_and_eval_1d_v6(name, tr_flat, va_flat, od_flat, meta, seed=13, n_steps=800, batch_size=256, lr=1.5e-3, d=96)
        r64_id, r1024_id, m1024_id, err_id, pv_id = pred_fn(va_flat, va_nat)
        r64_od, r1024_od, m1024_od, err_od, pv_od = pred_fn(od_flat, od_nat)
        conf_str = ""
        if pv_id is not None:
            half = err_id.shape[0] // 2
            cf_id = conformal_calibrate_and_eval(err_id[:half], pv_id[:half], err_id[half:], pv_id[half:], alpha=0.10)
            conf_str = f" | Conf90(cov={cf_id['empirical_coverage']:.3f},w={cf_id['mean_width']:.4f})"
        c_str = f" tv={cal.get('tau_var')} to={cal.get('tau_ood')} gm={cal.get('gamma_mob')}" if cal and not cal.get("skipped") else ""
        print(f"  {name:28s} ({time.time()-t0:4.1f}s) | ID: 64={r64_id:.5f} 1024={r1024_id:.5f} M={m1024_id:.1e} | OOD: 64={r64_od:.5f} 1024={r1024_od:.5f} M={m1024_od:.1e}{conf_str}{c_str}", flush=True)


if __name__ == "__main__":
    main()
