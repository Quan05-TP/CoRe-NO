"""Unified Training, Validation-Only Calibration, and Compute/Latency Profiling for CoRe-NO v5.0."""
from __future__ import annotations
import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .models_v5 import CoReNOFlux1D, CoReNOFlux2D, make_model_v5, make_model_2d_v5
from .losses import compute_coreno_loss, compute_pgnn_loss, compute_probconserv_loss, compute_aphynity_loss
from .models_2d import compute_coreno_2d_loss
from .support_gate import calibrate_risk_v5, DEFAULT_GATE


@torch.no_grad()
def benchmark_inference_latency(model: nn.Module, sample_args: tuple, sample_kwargs: dict, n_warmup: int = 5, n_runs: int = 20) -> Dict[str, float]:
    """Measure exact forward inference latency (ms/batch) and trainable parameter count."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    for _ in range(n_warmup):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            model(*sample_args, **sample_kwargs)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            model(*sample_args, **sample_kwargs)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    ms = 1000.0 * (time.perf_counter() - t0) / float(n_runs)
    model.train(was_training)
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return dict(parameters=n_params, trainable_parameters=n_trainable, latency_ms_per_batch=round(ms, 3))


def train_one_model_1d_v5(
    name: str,
    meta: dict,
    tr_flat: Dict[str, torch.Tensor],
    va_flat: Dict[str, torch.Tensor],
    *,
    seed: int = 13,
    n_steps: int = 1000,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    d: int = 96,
    device: Optional[torch.device] = None,
) -> nn.Module:
    if device is None:
        device = tr_flat["forcing_seq"].device
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    M_tr, L, forcing_ch = tr_flat["forcing_seq"].shape
    static_dim = tr_flat["static_inv"].shape[1]
    support_dim = tr_flat["support_vec"].shape[1]
    nz = tr_flat["phys_grid"].shape[1]
    phys_ch = tr_flat["phys_grid"].shape[2]
    hyst_dim = tr_flat["phys_hyst"].shape[1]
    ic_ch = bool(meta.get("ic_channel", False))
    closed = bool(meta.get("conserved_zero_moment", False))
    periodic = meta.get("periodic_domain", closed)
    periodic_dup = bool(meta.get("periodic_endpoint_dup", False))
    use_mt = bool(meta.get("use_multitask", True))

    model = make_model_v5(
        name,
        forcing_ch=forcing_ch, static_dim=static_dim, support_dim=support_dim,
        phys_ch=phys_ch, hyst_dim=hyst_dim, d=d, nz=nz,
        u_scale=meta["u_scale"], u_shift=meta["u_shift"],
        M_mean=meta["M_mean"], M_shape=meta["M_shape"],
        multitask=use_mt, ic_channel=ic_ch,
        conserved_zero_moment=closed,
        has_inversion_regime=bool(meta.get("has_inversion_regime", False)),
        periodic_domain=periodic,
        periodic_endpoint_dup=periodic_dup,
        use_hyst_gate=bool(meta.get("use_hyst_gate", use_mt)),
        dilations=(1, 2, 4, 8), hyst_lags=(4, 10, 20),
        **(meta.get("gate") or DEFAULT_GATE),
    ).to(device)

    # Strictly training-fold normalization, global Mahalanobis, AND local 3D physical-state Mahalanobis!
    fit_kw = dict(phys_hyst_train=tr_flat["phys_hyst"])
    if isinstance(model, CoReNOFlux1D):
        fit_kw["prior_train"] = tr_flat["phys_grid"][..., 0]
        if ic_ch:
            fit_kw["ic_train"] = tr_flat["static_inv"][:, -nz:]
    model.fit_support_and_stats(tr_flat["static_inv"], tr_flat["support_vec"], **fit_kw)

    if hasattr(model, "fit_residual_scale"):
        prior_q = tr_flat["phys_grid"][..., 0]
        if tr_flat["y_query"].shape[-1] == nz and (tr_flat["mask"] > 0.5).all():
            model.fit_residual_scale(prior_q, tr_flat["y_query"], tr_flat["mask"])
        else:
            from .models import interp_1d_uniform
            pq = interp_1d_uniform(prior_q, tr_flat["s_query"])
            model.fit_residual_scale(pq, tr_flat["y_query"], tr_flat["mask"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    huber_beta = float(meta.get("huber_beta", 0.5))
    M_va = va_flat["forcing_seq"].shape[0]
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    @torch.no_grad()
    def validation_mse(profile_stats: bool = False):
        sq_err = 0.0
        tot = 0.0
        rows = []
        for k in range(0, M_va, 512):
            sl = slice(k, min(M_va, k + 512))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ov = model(
                    va_flat["forcing_seq"][sl], va_flat["static_inv"][sl], va_flat["support_vec"][sl],
                    va_flat["phys_grid"][sl], va_flat["phys_hyst"][sl], s_query=va_flat["s_query"][sl],
                )
            diff = ov["u_query"].float() - va_flat["y_query"][sl]
            mask = va_flat["mask"][sl]
            if profile_stats:
                d2 = model.support_gate.mahalanobis_sq(va_flat["support_vec"][sl]).flatten()
                rows.append(torch.stack(((diff.square() * mask).sum(1), mask.sum(1), d2)))
            else:
                sq_err += float((diff.square() * mask).sum())
                tot += float(mask.sum())
        return torch.cat(rows, 1).cpu().numpy() if profile_stats else sq_err / max(tot, 1.0)

    model.train()
    eval_every = min(150, max(1, n_steps // 4))
    for step in range(1, n_steps + 1):
        idx = torch.tensor(rng.integers(0, M_tr, size=batch_size), device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                tr_flat["forcing_seq"][idx], tr_flat["static_inv"][idx], tr_flat["support_vec"][idx],
                tr_flat["phys_grid"][idx], tr_flat["phys_hyst"][idx], s_query=tr_flat["s_query"][idx],
            )
            args = (tr_flat["s_query"][idx], tr_flat["y_query"][idx], tr_flat["mask"][idx])
            kw = dict(
                lbl_struct=tr_flat["is_struct"][idx], lbl_collapse=tr_flat["is_collapse"][idx],
                lbl_inv=tr_flat["is_inv"][idx], lbl_trans=tr_flat["is_trans"][idx],
                lbl_front_s=tr_flat["front_s"][idx], use_multitask=use_mt, huber_beta=huber_beta,
            )
            if name in ("APHYNITY_Hybrid", "APHYNITY_FullPrior"):
                loss = compute_aphynity_loss(out, model.w_quad, *args, **kw)
            else:
                loss = compute_coreno_loss(out, *args, **kw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == n_steps:
            model.eval()
            val_rmse = math.sqrt(validation_mse())
            if val_rmse < best_val:
                best_val = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    train_sec = time.perf_counter() - t0
    model.validation = dict(best_rmse=best_val, selection="masked query RMSE", train_sec=round(train_sec, 2))
    if isinstance(model, CoReNOFlux1D) and model.use_support_gate and not model.static_gate and not model.fixed_lambda_one:
        if meta.get("calibrate_gate", True):
            model.validation.update(
                calibrate_risk_v5(model, lambda: validation_mse(profile_stats=True))
            )
    return model


def train_one_model_2d_v5(
    name: str,
    meta: dict,
    tr_d: Dict[str, torch.Tensor],
    va_d: Dict[str, torch.Tensor],
    *,
    seed: int = 13,
    n_steps: int = 1200,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    d: int = 48,
    device: Optional[torch.device] = None,
) -> nn.Module:
    if device is None:
        device = tr_d["u0_grid"].device
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    M_tr, out_ch, H, W = tr_d["u0_grid"].shape
    phys_ch = tr_d["phys_grid"].shape[1]
    static_dim = tr_d["static_inv"].shape[1]
    support_dim = tr_d["support_vec"].shape[1]
    closed = bool(meta.get("conserved_zero_moment", True))
    periodic = bool(meta.get("periodic_domain", False))

    model = make_model_2d_v5(
        name,
        static_dim=static_dim, support_dim=support_dim, phys_ch=phys_ch, out_ch=out_ch,
        d=d, grid_size=H, u_scale=meta["u_scale"], u_shift=meta["u_shift"],
        M_mean=meta["M_mean"], M_shape=meta["M_shape"],
        conserved_zero_moment=closed, periodic_domain=periodic,
    ).to(device)

    if isinstance(model, CoReNOFlux2D):
        model.fit_support_and_stats(
            tr_d["static_inv"], tr_d["support_vec"],
            prior_train=tr_d["phys_grid"][:, :out_ch], u0_train=tr_d["u0_grid"],
        )
        model.fit_residual_scale(tr_d["phys_grid"][:, :out_ch], tr_d["y_grid"])
    else:
        model.fit_support_and_stats(tr_d["static_inv"], tr_d["support_vec"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.04)
    huber_beta = float(meta.get("huber_beta", 0.1))
    M_va = va_d["u0_grid"].shape[0]
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    @torch.no_grad()
    def validation_mse(profile_stats: bool = False):
        sq_err = 0.0
        tot = 0.0
        rows = []
        for k in range(0, M_va, 128):
            sl = slice(k, min(M_va, k + 128))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ov = model(va_d["u0_grid"][sl], va_d["phys_grid"][sl], va_d["static_inv"][sl], va_d["support_vec"][sl])
            diff = ov["u_grid"].float() - va_d["y_grid"][sl]
            if profile_stats:
                d2 = model.support_gate.mahalanobis_sq(va_d["support_vec"][sl]).flatten()
                cnt = torch.full((diff.shape[0],), float(diff[0].numel()), device=device)
                rows.append(torch.stack((diff.square().sum(dim=(1, 2, 3)), cnt, d2)))
            else:
                sq_err += float(diff.square().sum())
                tot += float(diff.numel())
        return torch.cat(rows, 1).cpu().numpy() if profile_stats else sq_err / max(tot, 1.0)

    model.train()
    eval_every = min(150, max(1, n_steps // 4))
    for step in range(1, n_steps + 1):
        idx = torch.tensor(rng.integers(0, M_tr, size=batch_size), device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                tr_d["u0_grid"][idx], tr_d["phys_grid"][idx], tr_d["static_inv"][idx], tr_d["support_vec"][idx]
            )
            loss = compute_coreno_2d_loss(out, tr_d["y_grid"][idx], huber_beta=huber_beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == n_steps:
            model.eval()
            val_rmse = math.sqrt(validation_mse())
            if val_rmse < best_val:
                best_val = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    train_sec = time.perf_counter() - t0
    model.validation = dict(best_rmse=best_val, selection="2D grid RMSE", train_sec=round(train_sec, 2))
    if isinstance(model, CoReNOFlux2D) and model.use_support_gate and not model.static_gate and not model.fixed_lambda_one:
        if meta.get("calibrate_gate", True):
            model.validation.update(
                calibrate_risk_v5(model, lambda: validation_mse(profile_stats=True))
            )
    return model
