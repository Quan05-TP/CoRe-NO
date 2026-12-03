"""Benchmark 1: Forced 1D Nonlinear Convection-Diffusion with Buoyancy Reversal & Regime Collapse.

Domain-agnostic canonical forced dissipative PDE featuring:
  - Nonlinear state-dependent diffusivity D(u, du/ds, F(t)) with density reversal at u_md = 4.0
  - Moving steep internal interfaces & periodic abrupt regime collapses (structured <-> flat)
  - Structured unmodeled subgrid physics (internal-wave mixing, optical depth feedback,
    bottom flux, nonlinear wind sheltering) creating genuine ID physics-prior misspecification
  - Strict K-Fold Cross-Fitted Coarse Conservative 1D Physics Prior (5 global parameters)
  - Clean ID vs. Shifted-OOD splits (climate/forcing amplitude/domain-scale/hemisphere reflection)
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


def _generate_forcing_and_params(
    n_sys: int,
    n_steps: int,
    ood: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Generate heterogeneous system parameters & causal external boundary forcing sequences."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float32)  # daily steps, period = 180 steps (compact 2-cycle/year)
    period = 180.0

    if not ood:
        H = rng.uniform(10.0, 38.0, size=n_sys).astype(np.float32)
        kd = rng.uniform(0.25, 1.4, size=n_sys).astype(np.float32)
        t_mean = rng.uniform(8.0, 18.0, size=n_sys).astype(np.float32)
        t_amp = rng.uniform(8.0, 14.0, size=n_sys).astype(np.float32)
        w_base = rng.uniform(2.5, 5.5, size=n_sys).astype(np.float32)
        sw_base = rng.uniform(130.0, 220.0, size=n_sys).astype(np.float32)
        # Unmodeled latent subgrid parameters (partially correlated with observables!)
        shelter = rng.uniform(0.45, 1.15, size=n_sys).astype(np.float32)
        q_bot = rng.uniform(-0.8, 1.2, size=n_sys).astype(np.float32)
        phase_shift = np.zeros(n_sys, dtype=np.float32)  # Hemisphere +1
    else:
        # Strongly shifted OOD systems: deeper domains, shifted climate, stronger forcing, reflected phase!
        H = rng.uniform(42.0, 75.0, size=n_sys).astype(np.float32)
        kd = rng.uniform(0.10, 0.30, size=n_sys).astype(np.float32)
        sign = rng.choice([-1.0, 1.0], size=n_sys).astype(np.float32)
        t_mean = (13.0 + sign * rng.uniform(7.0, 10.5, size=n_sys)).astype(np.float32)
        t_amp = rng.uniform(13.5, 18.0, size=n_sys).astype(np.float32)
        w_base = rng.uniform(5.5, 8.5, size=n_sys).astype(np.float32)
        sw_base = rng.uniform(220.0, 295.0, size=n_sys).astype(np.float32)
        shelter = rng.uniform(0.65, 1.05, size=n_sys).astype(np.float32)
        q_bot = rng.uniform(-0.4, 0.6, size=n_sys).astype(np.float32)
        # Hemisphere-reflected calendar phase (pi shift -> tests symmetry invariance!)
        phase_shift = np.full(n_sys, math.pi, dtype=np.float32)

    # Generate realistic stochastic AR(1) weather + storm bursts
    T_air = np.zeros((n_sys, n_steps), dtype=np.float32)
    wind = np.zeros((n_sys, n_steps), dtype=np.float32)
    sw = np.zeros((n_sys, n_steps), dtype=np.float32)
    phase_aligned = np.zeros((n_sys, n_steps), dtype=np.float32)

    for i in range(n_sys):
        ph_true = 2.0 * math.pi * t / period + phase_shift[i]
        # True seasonal forcing follows hemisphere-true phase
        # AR(1) synoptic weather anomaly
        e_t = np.zeros(n_steps, dtype=np.float32)
        e_w = np.zeros(n_steps, dtype=np.float32)
        n1 = rng.normal(0.0, 1.4, size=n_steps)
        n2 = rng.normal(0.0, 1.0, size=n_steps)
        # Intermittent wind storm impulses triggering sharp regime collapses!
        storms = (rng.random(n_steps) < 0.045).astype(np.float32) * rng.uniform(4.0, 9.5, size=n_steps)
        for k in range(1, n_steps):
            e_t[k] = 0.78 * e_t[k - 1] + n1[k]
            e_w[k] = 0.60 * e_w[k - 1] + n2[k]
        T_air[i] = t_mean[i] - t_amp[i] * np.cos(ph_true) + e_t
        wind[i] = np.clip(w_base[i] * (1.0 + 0.25 * np.cos(ph_true)) + e_w + storms, 0.5, 22.0)
        sw[i] = np.clip(sw_base[i] * (1.0 - 0.55 * np.cos(ph_true)) + rng.normal(0.0, 15.0, size=n_steps), 15.0, 420.0)
        # Symmetry-invariant seasonal phase (aligned to thermal cycle, invariant to hemisphere flip!)
        phase_aligned[i] = (2.0 * math.pi * t / period) % (2.0 * math.pi)

    # Forcing tensor: (N_sys, T, 6) = [T_air/20, wind/8, sw/250, wind^3/300, sin(ph_aligned), cos(ph_aligned)]
    forcing = np.stack([
        T_air / 20.0,
        wind / 8.0,
        sw / 250.0,
        np.clip(wind ** 3 / 300.0, 0.0, 6.0),
        np.sin(phase_aligned),
        np.cos(phase_aligned),
    ], axis=-1).astype(np.float32)

    # Strictly symmetry-invariant static descriptors (NO raw lat/lon/hemisphere!)
    # [log(H)/4, log(kd+0.1), shelter_noisy, t_mean/20, t_amp/15, w_base/6, sw_base/200]
    static_inv = np.column_stack([
        np.log(H) / 4.0,
        np.log(kd + 0.1),
        shelter + rng.normal(0.0, 0.05, size=n_sys),
        t_mean / 20.0,
        t_amp / 15.0,
        w_base / 6.0,
        sw_base / 200.0,
    ]).astype(np.float32)

    raw_phys = dict(
        H=H, kd=kd, shelter=shelter, q_bot=q_bot,
        T_air=T_air, wind=wind, sw=sw,
        t_mean=t_mean, t_amp=t_amp, w_base=w_base, sw_base=sw_base,
    )
    return forcing, static_inv, raw_phys


@torch.no_grad()
def _simulate_true_pde(raw_phys: Dict[str, np.ndarray], nz_out: int = 32, device=None) -> np.ndarray:
    """High-fidelity ground-truth 1D nonlinear convection-diffusion with buoyancy reversal + subgrid physics."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nz = 48
    N_sys, n_steps = raw_phys["T_air"].shape
    dt = 86400.0
    rho_cp = 4.184e6

    H = torch.tensor(raw_phys["H"], device=dev, dtype=torch.float32).unsqueeze(1)       # (B, 1)
    kd = torch.tensor(raw_phys["kd"], device=dev, dtype=torch.float32).unsqueeze(1)
    sh = torch.tensor(raw_phys["shelter"], device=dev, dtype=torch.float32).unsqueeze(1)
    qb = torch.tensor(raw_phys["q_bot"], device=dev, dtype=torch.float32).unsqueeze(1)
    T_air = torch.tensor(raw_phys["T_air"], device=dev, dtype=torch.float32)
    wind = torch.tensor(raw_phys["wind"], device=dev, dtype=torch.float32)
    sw = torch.tensor(raw_phys["sw"], device=dev, dtype=torch.float32)

    s_f = torch.linspace(0.0, 1.0, nz + 1, device=dev)
    s_c = 0.5 * (s_f[:-1] + s_f[1:])
    dz = H / nz
    z_f = H * s_f.view(1, -1)
    z_int = H * s_f[1:-1].view(1, -1)
    # Two-band Beer-Lambert absorption
    att = 0.42 * torch.exp(-2.8 * z_f) + 0.58 * torch.exp(-kd * z_f)
    sw_frac = att[:, :-1] - att[:, 1:]
    sw_frac[:, -1] = sw_frac[:, -1] + att[:, -1]

    # Initial uniform cold state
    u = torch.tensor(raw_phys["t_mean"] - 0.5 * raw_phys["t_amp"], device=dev).clamp(1.0, 26.0).unsqueeze(1).repeat(1, nz)
    hist = torch.empty((N_sys, n_steps, nz_out), device=dev, dtype=torch.float32)
    zeros1 = torch.zeros((N_sys, 1), device=dev)

    for k in range(n_steps):
        ta = T_air[:, k:k + 1]
        w_eff = (wind[:, k:k + 1] * sh).clamp(0.3, 25.0)
        sw_k = sw[:, k:k + 1]

        # Nonlinear density reversal at T_md = 4.0 C!
        rho = 1000.0 * (1.0 - 8.0e-6 * (u - 4.0).square())
        N2 = (9.81 / 1000.0) * (rho[:, 1:] - rho[:, :-1]) / dz
        N2_pos = N2.clamp_min(0.0)
        # Strong Rayleigh-Taylor convective overturn when N^2 < 0!
        K_rt = 0.06 * torch.tanh(F.relu(-N2) / 1.5e-5)

        u_star = 1.15e-3 * w_eff
        z_rel = z_int / H
        l_m = 0.4 * z_int * (1.0 - z_rel).clamp_min(0.08)
        shear = (u_star / (0.4 * z_int.clamp_min(0.2))) * torch.exp(-0.35 * z_rel)
        Ri = (N2_pos / (shear.square() + 1e-7)).clamp(0.0, 1e5)

        # True subgrid eddy diffusivity + nonlinear internal-wave + optical coupling!
        K_wind = 1.65 * u_star * l_m * torch.exp(-1.4 * z_rel - 0.12 * kd * z_int) / (1.0 + 3.2 * (Ri + 1e-6).pow(1.05))
        # Extra unmodeled internal-wave deep mixing scaled by wind & depth
        K_iw = 2.8e-5 * (H / 20.0).pow(0.6) * (1.0 + 0.12 * w_eff) / (1.0 + 0.4 * Ri)
        K_z = (2.0e-6 + K_iw + K_rt + K_wind).clamp(2.0e-6, 0.10)

        # Nonlinear surface heat exchange (sensible + evaporation-like quadratic term!)
        h_s = (8.0 + 4.8 * w_eff) * (1.0 + 0.025 * F.relu(u[:, :1] - 10.0))
        q_sw_vol = (sw_k * 0.92 * sw_frac) / (rho_cp * dz)

        # Unmodeled nonlinear subgrid stratification-dependent surface bias + bottom heat flux
        q_surf = -h_s * (u[:, :1] - (ta + 0.9 * torch.tanh((ta - 12.0) / 8.0)))
        q_bot_src = (qb * 12.0) / (rho_cp * dz)

        G = dt * K_z / dz
        a = torch.cat([zeros1, -G], dim=1)
        c = torch.cat([-G, zeros1], dim=1)
        b = dz + F.pad(G, (0, 1)) + F.pad(G, (1, 0))
        rhs = dz * (u + dt * q_sw_vol)
        sf = dt / rho_cp
        b[:, 0:1] = b[:, 0:1] + sf * h_s
        rhs[:, 0:1] = rhs[:, 0:1] + sf * (q_surf + h_s * u[:, :1])
        rhs[:, -1:] = rhs[:, -1:] + dt * dz * q_bot_src
        u = thomas_solve(a, b, c, rhs).clamp(0.0, 38.0)

        # Resample to nz_out uniformly
        hist[:, k] = F.interpolate(u.unsqueeze(1), size=nz_out, mode="linear", align_corners=True).squeeze(1)

    return hist.cpu().numpy()


class CoarseConvDiffSolver(nn.Module):
    """Misspecified Coarse Conservation-Law 1D Physics Prior (only 5 shared parameters!).
    Conserves thermal energy and respects 4C buoyancy reversal, but OMITS subgrid internal waves,
    wind sheltering, bottom geothermal flux, nonlinear evaporation, and optical turbidity modulation.
    """

    def __init__(self, nz: int = 32):
        super().__init__()
        self.nz = nz
        self.log_cw = nn.Parameter(torch.tensor(math.log(1.1)))
        self.log_ari = nn.Parameter(torch.tensor(math.log(4.0)))
        self.log_hs = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_sw = nn.Parameter(torch.tensor(math.log(0.85)))
        self.log_kbg = nn.Parameter(torch.tensor(math.log(2.0e-5)))

    def simulate(self, raw_phys: Dict[str, np.ndarray], device=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run coarse conservative PDE over all systems -> returns (u_hist (B,T,Nz), hyst6 (B,T,6))."""
        dev = device or self.log_cw.device
        N_sys, n_steps = raw_phys["T_air"].shape
        dt = 86400.0
        rho_cp = 4.184e6
        nz = self.nz

        H = torch.tensor(raw_phys["H"], device=dev, dtype=torch.float32).unsqueeze(1)
        T_air = torch.tensor(raw_phys["T_air"], device=dev, dtype=torch.float32)
        wind = torch.tensor(raw_phys["wind"], device=dev, dtype=torch.float32)
        sw = torch.tensor(raw_phys["sw"], device=dev, dtype=torch.float32)

        s_f = torch.linspace(0.0, 1.0, nz + 1, device=dev)
        s_c = 0.5 * (s_f[:-1] + s_f[1:])
        dz = H / nz
        z_f = H * s_f.view(1, -1)
        z_int = H * s_f[1:-1].view(1, -1)
        z_c = H * s_c.view(1, -1)
        # Misspecified fixed turbidity kd_fixed = 0.65 (ignores true lake kd!)
        att = 0.45 * torch.exp(-3.0 * z_f) + 0.55 * torch.exp(-0.65 * z_f)
        sw_frac = att[:, :-1] - att[:, 1:]
        sw_frac[:, -1] = sw_frac[:, -1] + att[:, -1]

        cw = torch.exp(self.log_cw.clamp(-2.0, 2.0))
        ari = torch.exp(self.log_ari.clamp(-1.0, 4.0))
        hs_m = torch.exp(self.log_hs.clamp(-1.0, 1.0))
        csw = torch.exp(self.log_sw.clamp(-1.0, 0.5))
        kbg = torch.exp(self.log_kbg.clamp(-14.0, -7.0))

        u = torch.tensor(raw_phys["t_mean"] - 0.5 * raw_phys["t_amp"], device=dev).clamp(1.0, 26.0).unsqueeze(1).repeat(1, nz)
        u_hist = []
        st_hist = []
        ts_hist = []
        w3_hist = []
        zeros1 = torch.zeros((N_sys, 1), device=dev)

        for k in range(n_steps):
            ta = T_air[:, k:k + 1]
            wk = wind[:, k:k + 1]  # ignores true shelter!
            sw_k = sw[:, k:k + 1] * csw

            rho = 1000.0 * (1.0 - 8.0e-6 * (u.detach() - 4.0).square())
            N2 = (9.81 / 1000.0) * (rho[:, 1:] - rho[:, :-1]) / dz
            N2_pos = N2.clamp_min(0.0)
            K_rt = 0.05 * torch.tanh(F.relu(-N2) / 1.5e-5)

            u_star = 1.15e-3 * wk
            z_rel = z_int / H
            l_m = 0.4 * z_int * (1.0 - z_rel).clamp_min(0.08)
            shear = u_star / (0.4 * z_int.clamp_min(0.2))
            Ri = (N2_pos / (shear.square() + 1e-7)).clamp(0.0, 1e5)
            K_z = (kbg + K_rt + cw * u_star * l_m / (1.0 + ari * Ri)).clamp(1e-6, 0.10)

            h_s = hs_m * (7.5 + 4.0 * wk)
            q_sw_vol = (sw_k * sw_frac) / (rho_cp * dz)
            q_surf = -h_s * (u[:, :1] - ta)

            G = dt * K_z / dz
            a = torch.cat([zeros1, -G], dim=1)
            c = torch.cat([-G, zeros1], dim=1)
            b = dz + F.pad(G, (0, 1)) + F.pad(G, (1, 0))
            rhs = dz * (u + dt * q_sw_vol)
            sf = dt / rho_cp
            b[:, 0:1] = b[:, 0:1] + sf * h_s
            rhs[:, 0:1] = rhs[:, 0:1] + sf * (q_surf + h_s * u[:, :1])
            u = thomas_solve(a, b, c, rhs).clamp(0.0, 38.0)
            # Truncated BPTT every 32 steps during training for 10x faster GPU autograd!
            if u.requires_grad and (k + 1) % 32 == 0:
                u = u.detach()

            # Compute Schmidt stability St invariant for hysteresis gate
            rho_n = 1000.0 * (1.0 - 8.0e-6 * (u - 4.0).square())
            rho_bar = rho_n.mean(dim=1, keepdim=True)
            z_bar = z_c.mean(dim=1, keepdim=True)
            St = (9.81 * ((z_c - z_bar) * (rho_n - rho_bar) * dz).sum(dim=1)).clamp(-200.0, 1e5)
            u_hist.append(u)
            st_hist.append(St)
            ts_hist.append(u[:, 0])
            w3_hist.append(wk.squeeze(1) ** 3)

        u_all = torch.stack(u_hist, dim=1)   # (B, T, Nz)
        st_all = torch.stack(st_hist, dim=1) # (B, T)
        ts_all = torch.stack(ts_hist, dim=1) # (B, T)
        w3_all = torch.stack(w3_hist, dim=1) # (B, T)

        # Build 6 causal trajectory stability invariants
        st_l5 = F.pad(st_all[:, :-5], (5, 0), mode="replicate")
        st_l12 = F.pad(st_all[:, :-12], (12, 0), mode="replicate")
        ts_l5 = F.pad(ts_all[:, :-5], (5, 0), mode="replicate")
        dst5 = st_all - st_l5
        dst12 = st_all - st_l12
        dts5 = ts_all - ts_l5
        w_imp = F.avg_pool1d(F.pad(w3_all.unsqueeze(1), (6, 0), mode="replicate"), kernel_size=7, stride=1).squeeze(1)
        du_col = u_all[:, :, 0] - u_all[:, :, -1]

        hyst6 = torch.stack([
            torch.sign(st_all) * torch.log1p(st_all.abs()) / 8.0,
            torch.sign(dst5) * torch.log1p(dst5.abs()) / 6.0,
            torch.sign(dst12) * torch.log1p(dst12.abs()) / 6.0,
            dts5 / 5.0,
            torch.log1p(w_imp) / 6.0,
            du_col / 15.0,
        ], dim=-1)
        return u_all, hyst6


def fit_coarse_convdiff(raw_train: Dict[str, np.ndarray], u_true_train: np.ndarray,
                        eval_start: int, n_steps: int = 18, lr: float = 0.12, device=None) -> CoarseConvDiffSolver:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    solver = CoarseConvDiffSolver(nz=32).to(dev)
    opt = torch.optim.Adam(solver.parameters(), lr=lr)
    y_t = torch.tensor(u_true_train[:, eval_start:], device=dev, dtype=torch.float32)
    # Subsample up to 48 systems for fast smooth gradient fit
    N = y_t.shape[0]
    sub = np.arange(min(N, 48))
    raw_sub = {k: v[sub] for k, v in raw_train.items()}
    y_sub = y_t[sub]
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        u_p, _ = solver.simulate(raw_sub, device=dev)
        loss = F.smooth_l1_loss(u_p[:, eval_start:], y_sub, beta=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(solver.parameters(), 2.0)
        opt.step()
    return solver


def _pack_phys_grid(u_phys: np.ndarray) -> np.ndarray:
    """Build 4-channel physical base tensor: [u_phys, du/ds_norm, front_pos_broadcast, osc_norm]."""
    B, T, Nz = u_phys.shape
    grad = np.gradient(u_phys, 1.0 / (Nz - 1), axis=-1)
    peak = (np.argmax(np.abs(grad), axis=-1, keepdims=True).astype(np.float32) / (Nz - 1))
    osc = (u_phys.max(axis=-1, keepdims=True) - u_phys.min(axis=-1, keepdims=True)) / 15.0
    return np.stack([
        u_phys,
        np.clip(grad / 30.0, -3.0, 3.0),
        np.broadcast_to(peak, (B, T, Nz)),
        np.broadcast_to(osc, (B, T, Nz)),
    ], axis=-1).astype(np.float32)


def build_benchmark1_convdiff(
    n_train: int = 120, n_val: int = 30, n_id: int = 50, n_ood: int = 50,
    n_steps: int = 240, seq_len: int = 48, eval_stride: int = 2,
    k_sparse: int = 12, k_folds_cf: int = 4, seed: int = 101, device=None, test_seed: int | None = None,
) -> Dict:
    """Build complete Benchmark 1 dataset with strictly Cross-Fitted physics priors."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_start = 60  # after 60-step spinup & >= seq_len history

    splits_raw = {}
    for sname, n_s, ood_f, sd in [
        ("train", n_train, False, seed + 1),
        ("val", n_val, False, seed + 2),
        ("test_id", n_id, False, seed + 3 if test_seed is None else test_seed),
        ("test_ood", n_ood, True, seed + 4 if test_seed is None else test_seed + 1),
    ]:
        forc, st, raw_p = _generate_forcing_and_params(n_s, n_steps, ood=ood_f, seed=sd)
        u_true = _simulate_true_pde(raw_p, nz_out=32, device=dev)
        splits_raw[sname] = dict(forcing=forc, static=st, raw=raw_p, u_true=u_true)

    # Strict K-Fold Cross-Fitting of Coarse Physics Prior on Train!
    u_phys_tr_cf = np.zeros_like(splits_raw["train"]["u_true"])
    hyst_tr_cf = np.zeros((n_train, n_steps, 6), dtype=np.float32)
    fold_ids = np.arange(n_train) % k_folds_cf
    for kf in range(k_folds_cf):
        tr_idx = np.flatnonzero(fold_ids != kf)
        ho_idx = np.flatnonzero(fold_ids == kf)
        raw_tr_k = {k: v[tr_idx] for k, v in splits_raw["train"]["raw"].items()}
        raw_ho_k = {k: v[ho_idx] for k, v in splits_raw["train"]["raw"].items()}
        slv_k = fit_coarse_convdiff(raw_tr_k, splits_raw["train"]["u_true"][tr_idx], eval_start, device=dev)
        with torch.no_grad():
            up, hy = slv_k.simulate(raw_ho_k, device=dev)
        u_phys_tr_cf[ho_idx] = up.cpu().numpy()
        hyst_tr_cf[ho_idx] = hy.cpu().numpy()

    # Full-train fitted solver for val / test_id / test_ood (zero test leakage!)
    slv_full = fit_coarse_convdiff(splits_raw["train"]["raw"], splits_raw["train"]["u_true"], eval_start, device=dev)
    splits_raw["train"]["u_phys"] = u_phys_tr_cf
    splits_raw["train"]["hyst"] = hyst_tr_cf
    for sname in ("val", "test_id", "test_ood"):
        with torch.no_grad():
            up, hy = slv_full.simulate(splits_raw[sname]["raw"], device=dev)
        splits_raw[sname]["u_phys"] = up.cpu().numpy()
        splits_raw[sname]["hyst"] = hy.cpu().numpy()

    # Slice evaluation time indices (every eval_stride steps from eval_start .. n_steps-1)
    t_eval = np.arange(eval_start, n_steps, eval_stride, dtype=np.int32)
    osc_col, osc_str = 1.2, 2.5

    dataset = {
        "meta": {
            "name": "Bench1_ForcedConvDiff",
            "forcing_ch": 6, "static_dim": 7, "support_dim": 13,
            "phys_ch": 4, "hyst_dim": 6, "seq_len": seq_len, "nz": 32,
            "u_scale": 10.0, "u_shift": 12.0, "M_mean": 12.0, "M_shape": 14.0,
            "osc_collapse_thr": osc_col, "osc_struct_thr": osc_str, "inv_check": True,
            "dilations": (1, 2, 4, 8, 16), "hyst_lags": (4, 10, 20),
        }
    }

    for sname in ("train", "val", "test_id", "test_ood"):
        d = splits_raw[sname]
        N = len(d["static"])
        Te = len(t_eval)
        # Build sliding causal forcing windows (N, Te, seq_len, 6)
        f_win = np.stack([d["forcing"][:, t - seq_len + 1:t + 1, :] for t in t_eval], axis=1).astype(np.float32)
        # Support vector = [static_inv (7), forcing window mean (4 non-phase) + std (2)] = 13 dims!
        f_mean4 = f_win[:, :, :, :4].mean(axis=2)
        f_std2 = f_win[:, :, :, :2].std(axis=2)
        st_b = np.broadcast_to(d["static"][:, None, :], (N, Te, d["static"].shape[-1]))
        sup_vec = np.concatenate([st_b, f_mean4, f_std2], axis=-1).astype(np.float32)

        u_tr_e = d["u_true"][:, t_eval, :]
        u_ph_e = d["u_phys"][:, t_eval, :]
        p_grid = _pack_phys_grid(u_ph_e)
        h_e = d["hyst"][:, t_eval, :]
        lbl = extract_profile_regime_labels(u_tr_e, osc_col, osc_str, inv_check=True)
        sq, yq, mq = make_sparse_queries(u_tr_e, k_sparse=k_sparse, seed=seed + zlib.crc32(sname.encode()), obs_noise=0.05 if sname == "train" else 0.0)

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
