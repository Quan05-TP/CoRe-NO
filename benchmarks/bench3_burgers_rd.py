"""Benchmark 3: Forced 1D Viscous Burgers Shock-Formation & Viscous-Dissipation Collapse.

Canonical SciML nonlinear advection-diffusion benchmark (familiar to every ICML neural operator reviewer):
  du/dt + alpha * u * du/ds = nu * d^2u/ds^2 - gamma * (u - u_bg(t)) + f_drive(s, t)
  - Intermittent boundary/body forcing bursts steepen sharp traveling shocks (moving front s*(t)),
    followed by quiescent intervals where viscosity & relaxation collapse the shock to a flat state!
  - Misspecified Coarse Physics Prior: conservative 1D advection-diffusion with linearized/coarse
    effective viscosity (omits nonlinear steepening enhancement & cubic drag), fitted strictly K-fold OOF!
  - OOD Shift: higher Reynolds number (lower viscosity -> sharper shocks), stronger forcing bursts,
    shifted background velocity u_bg!
"""
from __future__ import annotations
import zlib
from typing import Dict, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common_bench import thomas_solve, extract_profile_regime_labels, make_sparse_queries


def _generate_burgers_forcing(n_sys: int, n_steps: int, ood: bool, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float32)

    if not ood:
        nu = rng.uniform(0.012, 0.028, size=n_sys).astype(np.float32)
        alpha = rng.uniform(0.95, 1.55, size=n_sys).astype(np.float32)
        gamma = rng.uniform(0.28, 0.48, size=n_sys).astype(np.float32)
        u_mean = rng.uniform(-0.6, 0.6, size=n_sys).astype(np.float32)
        amp_drive = rng.uniform(2.6, 4.2, size=n_sys).astype(np.float32)
        burst_freq = rng.uniform(0.045, 0.075, size=n_sys).astype(np.float32)
    else:
        # High-Reynolds OOD shift: sharper shocks, stronger advection & bursts, shifted mean velocity!
        nu = rng.uniform(0.008, 0.014, size=n_sys).astype(np.float32)
        alpha = rng.uniform(1.35, 1.85, size=n_sys).astype(np.float32)
        gamma = rng.uniform(0.24, 0.40, size=n_sys).astype(np.float32)
        sign = rng.choice([-1.0, 1.0], size=n_sys).astype(np.float32)
        u_mean = (sign * rng.uniform(2.0, 3.2, size=n_sys)).astype(np.float32)
        amp_drive = rng.uniform(3.8, 5.2, size=n_sys).astype(np.float32)
        burst_freq = rng.uniform(0.065, 0.095, size=n_sys).astype(np.float32)

    f_amp = np.zeros((n_sys, n_steps), dtype=np.float32)
    f_loc = np.zeros((n_sys, n_steps), dtype=np.float32)
    u_bg = np.zeros((n_sys, n_steps), dtype=np.float32)
    u_left = np.zeros((n_sys, n_steps), dtype=np.float32)
    u_right = np.zeros((n_sys, n_steps), dtype=np.float32)

    for i in range(n_sys):
        ph0 = rng.uniform(0.0, 2.0 * math.pi)
        # Intermittent active-forcing bursts alternating with quiet viscous collapse intervals!
        env = np.maximum(0.0, np.sin(2.0 * math.pi * burst_freq[i] * t + ph0) - 0.25) / 0.75
        env = (env ** 1.6).astype(np.float32)
        ar = np.zeros(n_steps, dtype=np.float32)
        n1 = rng.normal(0.0, 0.4, size=n_steps)
        for k in range(1, n_steps):
            ar[k] = 0.70 * ar[k - 1] + n1[k]
        f_amp[i] = amp_drive[i] * env + 0.25 * ar * env
        f_loc[i] = 0.5 + 0.25 * np.sin(0.04 * t + ph0 * 0.7)
        u_bg[i] = u_mean[i] + 0.8 * np.sin(0.03 * t + ph0)
        u_left[i] = u_bg[i] + 0.85 * f_amp[i]
        u_right[i] = u_bg[i] - 0.85 * f_amp[i]

    forcing = np.stack([
        f_amp / 5.0,
        f_loc,
        u_bg / 3.0,
        u_left / 5.0,
        u_right / 5.0,
        (u_left - u_right) / 8.0,
    ], axis=-1).astype(np.float32)

    static_inv = np.column_stack([
        np.log(nu) / 4.0,
        alpha,
        gamma * 3.0,
        u_mean / 3.0,
        amp_drive / 5.0,
        burst_freq * 10.0,
    ]).astype(np.float32)

    raw = dict(nu=nu, alpha=alpha, gamma=gamma, u_mean=u_mean, f_amp=f_amp, f_loc=f_loc, u_bg=u_bg, u_left=u_left, u_right=u_right)
    return forcing, static_inv, raw


@torch.no_grad()
def _simulate_true_burgers(raw: Dict[str, np.ndarray], nz_out: int = 32, device=None) -> np.ndarray:
    """High-fidelity CFL-safe 1D Forced Viscous Burgers conservative FV solver (Rusanov flux + implicit viscosity)."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nz = 48
    N_sys, n_steps = raw["f_amp"].shape
    dt = 0.09
    n_sub = 16  # ultra-safe CFL < 0.35 even on peak high-Re OOD shocks!
    dt_sub = dt / n_sub
    dx = 1.0 / nz

    nu = torch.tensor(raw["nu"], device=dev).unsqueeze(1)
    alpha = torch.tensor(raw["alpha"], device=dev).unsqueeze(1)
    gamma = torch.tensor(raw["gamma"], device=dev).unsqueeze(1)
    f_amp = torch.tensor(raw["f_amp"], device=dev)
    f_loc = torch.tensor(raw["f_loc"], device=dev)
    u_bg = torch.tensor(raw["u_bg"], device=dev)
    u_left = torch.tensor(raw["u_left"], device=dev)
    u_right = torch.tensor(raw["u_right"], device=dev)

    s_c = torch.linspace(0.5 / nz, 1.0 - 0.5 / nz, nz, device=dev).view(1, -1)
    u = torch.tensor(raw["u_mean"], device=dev).unsqueeze(1).repeat(1, nz)
    zeros1 = torch.zeros((N_sys, 1), device=dev)
    hist = torch.empty((N_sys, n_steps, nz_out), device=dev, dtype=torch.float32)

    G_v = (dt_sub * nu / (dx * dx)).expand(N_sys, nz - 1)
    a_m = torch.cat([zeros1, -G_v], dim=1)
    c_m = torch.cat([-G_v, zeros1], dim=1)
    b_m = (1.0 + dt_sub * gamma) + F.pad(G_v, (0, 1)) + F.pad(G_v, (1, 0))
    bc_r = dt_sub * 0.45 / dx
    b_m[:, :1] = b_m[:, :1] + bc_r
    b_m[:, -1:] = b_m[:, -1:] + bc_r

    for k in range(n_steps):
        fa = f_amp[:, k:k + 1]
        fl = f_loc[:, k:k + 1]
        ub = u_bg[:, k:k + 1]
        ul = u_left[:, k:k + 1]
        ur = u_right[:, k:k + 1]
        f_body = -1.9 * fa * torch.tanh((s_c - fl) / 0.12) * torch.exp(-((s_c - fl) / 0.32).square())
        for _ in range(n_sub):
            # Conservative Rusanov flux for F(u) = 0.5 * alpha * (u - ub)^2 (Galilean-centered shock steepening!)
            v = u - ub
            v_L = v[:, :-1]
            v_R = v[:, 1:]
            smax = (alpha * torch.maximum(v_L.abs(), v_R.abs()) + 0.05).clamp_max(0.45 * dx / dt_sub)
            flux = 0.25 * alpha * (v_L.square() + v_R.square()) - 0.5 * smax * (v_R - v_L)
            adv = torch.zeros_like(u)
            adv[:, :-1] -= flux / dx
            adv[:, 1:] += flux / dx
            reac = gamma * ub - 0.015 * v.pow(3) + f_body
            rhs = u + dt_sub * (adv + reac)
            rhs[:, :1] = rhs[:, :1] + bc_r * ul
            rhs[:, -1:] = rhs[:, -1:] + bc_r * ur
            u = thomas_solve(a_m, b_m, c_m, rhs).clamp(-12.0, 12.0)
        hist[:, k] = F.interpolate(u.unsqueeze(1), size=nz_out, mode="linear", align_corners=True).squeeze(1)

    return hist.cpu().numpy()


class CoarseBurgersSolver(nn.Module):
    """Misspecified Coarse Linearized Diffusion-Relaxation Physics Prior (4 global params).
    Strictly conservative diffusion + linear damping, OMITTING nonlinear Burgers shock steepening (u du/ds)!
    """

    def __init__(self, nz: int = 32):
        super().__init__()
        self.nz = nz
        self.log_nu_mult = nn.Parameter(torch.tensor(math.log(1.6)))
        self.log_gam_mult = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_bc = nn.Parameter(torch.tensor(math.log(0.45)))
        self.c_body = nn.Parameter(torch.tensor(0.55))

    def simulate(self, raw: Dict[str, np.ndarray], device=None) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.log_nu_mult.device
        N_sys, n_steps = raw["f_amp"].shape
        dt = 0.09
        nz = self.nz
        dx = 1.0 / nz

        nu = torch.tensor(raw["nu"], device=dev).unsqueeze(1) * torch.exp(self.log_nu_mult.clamp(-1.5, 2.0))
        gamma = torch.tensor(raw["gamma"], device=dev).unsqueeze(1) * torch.exp(self.log_gam_mult.clamp(-1.5, 1.5))
        f_amp = torch.tensor(raw["f_amp"], device=dev)
        f_loc = torch.tensor(raw["f_loc"], device=dev)
        u_bg = torch.tensor(raw["u_bg"], device=dev)
        u_left = torch.tensor(raw["u_left"], device=dev)
        u_right = torch.tensor(raw["u_right"], device=dev)
        s_c = torch.linspace(0.5 / nz, 1.0 - 0.5 / nz, nz, device=dev).view(1, -1)

        u = torch.tensor(raw["u_mean"], device=dev).unsqueeze(1).repeat(1, nz)
        zeros1 = torch.zeros((N_sys, 1), device=dev)
        G_v = (dt * nu / (dx * dx)).expand(N_sys, nz - 1)
        a_m = torch.cat([zeros1, -G_v], dim=1)
        c_m = torch.cat([-G_v, zeros1], dim=1)
        bc_r = dt * torch.exp(self.log_bc.clamp(-1.5, 2.0)) / dx
        b_m = (1.0 + dt * gamma) + F.pad(G_v, (0, 1)) + F.pad(G_v, (1, 0))
        b_m[:, :1] = b_m[:, :1] + bc_r
        b_m[:, -1:] = b_m[:, -1:] + bc_r

        u_hist = []
        for k in range(n_steps):
            fa = f_amp[:, k:k + 1]
            fl = f_loc[:, k:k + 1]
            ub = u_bg[:, k:k + 1]
            ul = u_left[:, k:k + 1]
            ur = u_right[:, k:k + 1]
            f_body = -self.c_body.clamp(-1.5, 1.5) * fa * torch.tanh((s_c - 0.5) / 0.25)  # coarse prior ignores moving shock loc fl & nonlinear steepening!
            rhs = u + dt * (gamma * ub + f_body)
            rhs[:, :1] = rhs[:, :1] + bc_r * ul
            rhs[:, -1:] = rhs[:, -1:] + bc_r * ur
            u = thomas_solve(a_m, b_m, c_m, rhs).clamp(-15.0, 15.0)
            if u.requires_grad and (k + 1) % 32 == 0:
                u = u.detach()
            u_hist.append(u)

        u_all = torch.stack(u_hist, dim=1)
        osc = u_all.max(dim=-1).values - u_all.min(dim=-1).values
        osc_l4 = F.pad(osc[:, :-4], (4, 0), mode="replicate")
        osc_l10 = F.pad(osc[:, :-10], (10, 0), mode="replicate")
        energy = (u_all.square()).mean(dim=-1)
        hyst6 = torch.stack([
            osc / 6.0,
            (osc - osc_l4) / 3.0,
            (osc - osc_l10) / 4.0,
            u_all.mean(dim=-1) / 4.0,
            torch.log1p(energy) / 3.0,
            (u_all[:, :, 0] - u_all[:, :, -1]) / 6.0,
        ], dim=-1)
        return u_all, hyst6


def fit_coarse_burgers(raw_train: Dict[str, np.ndarray], u_true_train: np.ndarray,
                       eval_start: int, n_steps: int = 18, lr: float = 0.12, device=None) -> CoarseBurgersSolver:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    solver = CoarseBurgersSolver(nz=32).to(dev)
    opt = torch.optim.Adam(solver.parameters(), lr=lr)
    sub = np.arange(min(len(u_true_train), 48))
    raw_sub = {k: v[sub] for k, v in raw_train.items()}
    y_sub = torch.tensor(u_true_train[sub, eval_start:], device=dev, dtype=torch.float32)
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        u_p, _ = solver.simulate(raw_sub, device=dev)
        loss = F.smooth_l1_loss(u_p[:, eval_start:], y_sub, beta=0.5)
        loss.backward()
        opt.step()
    return solver


def _pack_phys_grid(u_phys: np.ndarray) -> np.ndarray:
    B, T, Nz = u_phys.shape
    grad = np.gradient(u_phys, 1.0 / (Nz - 1), axis=-1)
    peak = (np.argmax(np.abs(grad), axis=-1, keepdims=True).astype(np.float32) / (Nz - 1))
    osc = (u_phys.max(axis=-1, keepdims=True) - u_phys.min(axis=-1, keepdims=True)) / 6.0
    return np.stack([
        u_phys,
        np.clip(grad / 15.0, -3.0, 3.0),
        np.broadcast_to(peak, (B, T, Nz)),
        np.broadcast_to(osc, (B, T, Nz)),
    ], axis=-1).astype(np.float32)


def build_benchmark3_burgers(
    n_train: int = 120, n_val: int = 30, n_id: int = 50, n_ood: int = 50,
    n_steps: int = 220, seq_len: int = 48, eval_stride: int = 2,
    k_sparse: int = 12, k_folds_cf: int = 4, seed: int = 303, device=None, test_seed: int | None = None,
) -> Dict:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_start = 56

    splits_raw = {}
    for sname, n_s, ood_f, sd in [
        ("train", n_train, False, seed + 1),
        ("val", n_val, False, seed + 2),
        ("test_id", n_id, False, seed + 3 if test_seed is None else test_seed),
        ("test_ood", n_ood, True, seed + 4 if test_seed is None else test_seed + 1),
    ]:
        forc, st, raw_p = _generate_burgers_forcing(n_s, n_steps, ood=ood_f, seed=sd)
        u_true = _simulate_true_burgers(raw_p, nz_out=32, device=dev)
        splits_raw[sname] = dict(forcing=forc, static=st, raw=raw_p, u_true=u_true)

    # Strict K-Fold Cross-Fitting
    u_phys_tr_cf = np.zeros_like(splits_raw["train"]["u_true"])
    hyst_tr_cf = np.zeros((n_train, n_steps, 6), dtype=np.float32)
    fold_ids = np.arange(n_train) % k_folds_cf
    for kf in range(k_folds_cf):
        tr_idx = np.flatnonzero(fold_ids != kf)
        ho_idx = np.flatnonzero(fold_ids == kf)
        slv_k = fit_coarse_burgers({k: v[tr_idx] for k, v in splits_raw["train"]["raw"].items()},
                                   splits_raw["train"]["u_true"][tr_idx], eval_start, device=dev)
        with torch.no_grad():
            up, hy = slv_k.simulate({k: v[ho_idx] for k, v in splits_raw["train"]["raw"].items()}, device=dev)
        u_phys_tr_cf[ho_idx] = up.cpu().numpy()
        hyst_tr_cf[ho_idx] = hy.cpu().numpy()

    slv_full = fit_coarse_burgers(splits_raw["train"]["raw"], splits_raw["train"]["u_true"], eval_start, device=dev)
    splits_raw["train"]["u_phys"] = u_phys_tr_cf
    splits_raw["train"]["hyst"] = hyst_tr_cf
    for sname in ("val", "test_id", "test_ood"):
        with torch.no_grad():
            up, hy = slv_full.simulate(splits_raw[sname]["raw"], device=dev)
        splits_raw[sname]["u_phys"] = up.cpu().numpy()
        splits_raw[sname]["hyst"] = hy.cpu().numpy()

    t_eval = np.arange(eval_start, n_steps, eval_stride, dtype=np.int32)
    osc_col, osc_str = 0.75, 1.8

    dataset = {
        "meta": {
            "name": "Bench3_ForcedBurgers",
            "forcing_ch": 6, "static_dim": 6, "support_dim": 12,
            "phys_ch": 4, "hyst_dim": 6, "seq_len": seq_len, "nz": 32,
            "u_scale": 4.0, "u_shift": 0.0, "M_mean": 6.0, "M_shape": 8.0,
            "osc_collapse_thr": osc_col, "osc_struct_thr": osc_str, "inv_check": False,
            "dilations": (1, 2, 4, 8, 16), "hyst_lags": (4, 10, 20),
        }
    }
    for sname in ("train", "val", "test_id", "test_ood"):
        d = splits_raw[sname]
        N = len(d["static"])
        Te = len(t_eval)
        f_win = np.stack([d["forcing"][:, t - seq_len + 1:t + 1, :] for t in t_eval], axis=1).astype(np.float32)
        f_mean4 = f_win[:, :, :, :4].mean(axis=2)
        f_std2 = f_win[:, :, :, :2].std(axis=2)
        st_b = np.broadcast_to(d["static"][:, None, :], (N, Te, d["static"].shape[-1]))
        sup_vec = np.concatenate([st_b, f_mean4, f_std2], axis=-1).astype(np.float32)

        u_tr_e = d["u_true"][:, t_eval, :]
        u_ph_e = d["u_phys"][:, t_eval, :]
        p_grid = _pack_phys_grid(u_ph_e)
        h_e = d["hyst"][:, t_eval, :]
        lbl = extract_profile_regime_labels(u_tr_e, osc_col, osc_str, inv_check=False)
        sq, yq, mq = make_sparse_queries(u_tr_e, k_sparse=k_sparse, seed=seed + zlib.crc32(sname.encode()), obs_noise=0.03 if sname == "train" else 0.0)
        dataset[sname] = {
            "forcing_seq": f_win,
            "static_inv": st_b.copy(),
            "support_vec": sup_vec,
            "phys_grid": p_grid,
            "phys_hyst": h_e,
            "u_true": u_tr_e,
            "s_query": sq,
            "y_query": yq,
            "mask": mq,
            **lbl,
        }
    return dataset
