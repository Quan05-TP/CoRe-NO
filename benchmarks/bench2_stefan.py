"""Benchmark 2: Forced 1D Two-Phase Stefan Melting/Freezing Moving-Boundary Problem.

Canonical computational-physics / phase-change benchmark (completely outside limnology!):
  - Enthalpy-formulated 1D slab with distinct solid/liquid thermal conductivities (k_sol != k_liq),
    sharp latent heat jump L_lat at T_m = 0, and periodic cyclic boundary heat flux forcing
  - Produces razor-sharp moving solid-liquid phase interface s*(t) that periodically forms
    and collapses into homogeneous fully-melted or fully-frozen single-phase regimes!
  - Misspecified Coarse Physics Prior: single-phase effective-diffusivity heat conduction solver
    (conserves total thermal energy, bounded OOD, but misses latent-heat plateau & phase conductivity jump)
  - OOD Shift: higher latent heat / Stefan number, stronger boundary flux, shifted ambient baseline, thicker slabs
"""
from __future__ import annotations
import zlib
from typing import Dict, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common_bench import phase_interface
from .common_bench import thomas_solve, extract_profile_regime_labels, make_sparse_queries


def _generate_stefan_forcing(n_sys: int, n_steps: int, ood: bool, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float32)
    period = 120.0

    if not ood:
        L_slab = rng.uniform(0.7, 1.6, size=n_sys).astype(np.float32)
        k_sol = rng.uniform(2.0, 3.4, size=n_sys).astype(np.float32)
        k_liq = rng.uniform(0.35, 0.75, size=n_sys).astype(np.float32)
        L_lat = rng.uniform(6.0, 12.0, size=n_sys).astype(np.float32)  # strong latent enthalpy jump -> genuine Stefan misspecification!
        t_mean = rng.uniform(-1.5, 1.5, size=n_sys).astype(np.float32)
        t_amp = rng.uniform(8.5, 13.5, size=n_sys).astype(np.float32)
        q_rad = rng.uniform(0.6, 1.8, size=n_sys).astype(np.float32)
    else:
        # Shifted materials & operating regime: larger slabs, higher latent heat, stronger cyclic heating/cooling
        L_slab = rng.uniform(1.8, 2.8, size=n_sys).astype(np.float32)
        k_sol = rng.uniform(3.4, 4.8, size=n_sys).astype(np.float32)
        k_liq = rng.uniform(0.22, 0.45, size=n_sys).astype(np.float32)
        L_lat = rng.uniform(12.5, 19.0, size=n_sys).astype(np.float32)
        sign = rng.choice([-1.0, 1.0], size=n_sys).astype(np.float32)
        t_mean = (sign * rng.uniform(4.5, 7.5, size=n_sys)).astype(np.float32)
        t_amp = rng.uniform(14.5, 20.0, size=n_sys).astype(np.float32)
        q_rad = rng.uniform(1.8, 3.0, size=n_sys).astype(np.float32)

    T_bc = np.zeros((n_sys, n_steps), dtype=np.float32)
    Q_in = np.zeros((n_sys, n_steps), dtype=np.float32)
    T_bot = np.zeros((n_sys, n_steps), dtype=np.float32)
    ph = np.zeros((n_sys, n_steps), dtype=np.float32)

    for i in range(n_sys):
        p0 = rng.uniform(0.0, 2.0 * math.pi)
        phase = (2.0 * math.pi * t / period + p0)
        ar = np.zeros(n_steps, dtype=np.float32)
        n1 = rng.normal(0.0, 0.9, size=n_steps)
        # Occasional sudden thermal shock pulses (melt/freeze collapse triggers!)
        pulses = (rng.random(n_steps) < 0.05).astype(np.float32) * rng.choice([-1.0, 1.0], size=n_steps) * rng.uniform(2.5, 5.5, size=n_steps)
        for k in range(1, n_steps):
            ar[k] = 0.72 * ar[k - 1] + n1[k]
        T_bc[i] = t_mean[i] + t_amp[i] * np.sin(phase) + ar + pulses
        Q_in[i] = np.clip(q_rad[i] * (1.0 + 0.65 * np.sin(phase - 0.3)) + rng.normal(0.0, 0.20, size=n_steps), 0.0, 5.0)
        # Bottom boundary tracks bulk thermal cycle with moderate lag -> balanced structured & single-phase collapse regimes!
        T_bot[i] = t_mean[i] + 0.55 * t_amp[i] * np.sin(phase - 0.85)
        ph[i] = phase % (2.0 * math.pi)

    forcing = np.stack([
        T_bc / 15.0,
        Q_in / 3.0,
        T_bot / 15.0,
        np.abs(T_bc) / 15.0,
        np.sin(ph),
        np.cos(ph),
    ], axis=-1).astype(np.float32)

    static_inv = np.column_stack([
        np.log(L_slab + 0.2),
        k_sol / 3.0,
        k_liq / 1.0,
        L_lat / 5.0,
        t_mean / 10.0,
        t_amp / 15.0,
        q_rad / 2.0,
    ]).astype(np.float32)

    raw = dict(L_slab=L_slab, k_sol=k_sol, k_liq=k_liq, L_lat=L_lat, T_bc=T_bc, Q_in=Q_in, T_bot=T_bot, t_mean=t_mean)
    return forcing, static_inv, raw


def _enthalpy_to_temp(H_val: torch.Tensor, L_lat: torch.Tensor, eps_m: float = 0.25) -> Tuple[torch.Tensor, torch.Tensor]:
    """Smooth two-phase enthalpy-to-temperature map T(H) & liquid fraction f_liq in [0, 1].
    Solid: H < 0 -> T = H; Mushy zone: 0 <= H <= L_lat -> T ~ 0; Liquid: H > L_lat -> T = H - L_lat.
    """
    # Exact C^1 smooth piecewise mapping (softplus transition of width eps_m)
    T_sol = -F.softplus(-H_val / eps_m) * eps_m
    T_liq = F.softplus((H_val - L_lat) / eps_m) * eps_m
    T = T_sol + T_liq
    f_liq = torch.clamp(H_val / L_lat.clamp_min(0.1), 0.0, 1.0)
    return T, f_liq


@torch.no_grad()
def _simulate_true_stefan(raw: Dict[str, np.ndarray], nz_out: int = 32, device=None, budget=None) -> np.ndarray:
    """Unconditionally stable implicit Apparent-Heat-Capacity 1D Two-Phase Stefan FV solver.
    C_app(T) * dT/dt = d/dx( k(T) dT/dx ) + Q_int, with sharp mushy-zone latent heat peak
    C_app(T) = 1 + L_lat * f_liq * (1-f_liq) / 0.75. An optional budget
    records native-cell enthalpy changes and integrated source/boundary inputs.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nz = 48
    N_sys, n_steps = raw["T_bc"].shape
    dt = 0.08
    n_sub = 2
    dt_sub = dt / n_sub
    eps_m = 0.75  # mushy zone half-width -> sharp moving phase front!

    L_slab = torch.tensor(raw["L_slab"], device=dev).unsqueeze(1)
    k_sol = torch.tensor(raw["k_sol"], device=dev).unsqueeze(1)
    k_liq = torch.tensor(raw["k_liq"], device=dev).unsqueeze(1)
    L_lat = torch.tensor(raw["L_lat"], device=dev).unsqueeze(1)
    T_bc = torch.tensor(raw["T_bc"], device=dev)
    Q_in = torch.tensor(raw["Q_in"], device=dev)
    T_bot = torch.tensor(raw["T_bot"], device=dev)

    dx = L_slab / nz
    s_c = torch.linspace(0.5 / nz, 1.0 - 0.5 / nz, nz, device=dev).view(1, -1)
    pen_profile = torch.exp(-3.2 * s_c)
    pen_profile = pen_profile / pen_profile.mean(dim=-1, keepdim=True)

    T_cur = torch.tensor(raw["t_mean"], device=dev).unsqueeze(1).repeat(1, nz)
    zeros1 = torch.zeros((N_sys, 1), device=dev)
    hist = torch.empty((N_sys, n_steps, nz_out), device=dev, dtype=torch.float32)

    if budget is not None:
        changes = torch.zeros_like(T_bc)
        inputs = torch.zeros_like(T_bc)
    for k in range(n_steps):
        t_top = T_bc[:, k:k + 1]
        q_k = Q_in[:, k:k + 1]
        t_bt = T_bot[:, k:k + 1]
        for _ in range(n_sub):
            # Smooth liquid fraction f_liq(T) = sigmoid(T / eps_m) & exact latent heat peak df_liq/dT!
            sig = torch.sigmoid(T_cur / eps_m)
            df_dT = sig * (1.0 - sig) / eps_m
            c_app = 1.0 + L_lat * df_dT
            # Phase-dependent conductivity + buoyancy stirring in warm liquid phase
            k_cell = k_sol * (1.0 - sig) + k_liq * sig * (1.0 + 0.55 * F.relu(T_cur) / 10.0)
            k_if = 2.0 * k_cell[:, :-1] * k_cell[:, 1:] / (k_cell[:, :-1] + k_cell[:, 1:] + 1e-6)
            G = dt_sub * k_if / dx
            a = torch.cat([zeros1, -G], dim=1)
            c = torch.cat([-G, zeros1], dim=1)
            cap = c_app * dx
            b = cap + F.pad(G, (0, 1)) + F.pad(G, (1, 0))
            h_top = 3.6 * (1.0 + 0.15 * sig[:, :1])
            h_bot = 2.4
            sf_t = dt_sub * h_top
            sf_b = dt_sub * h_bot
            b[:, :1] = b[:, :1] + sf_t
            b[:, -1:] = b[:, -1:] + sf_b
            src = 0.65 * q_k * pen_profile * (0.35 + 0.65 * sig)
            rhs = cap * T_cur + dt_sub * dx * src
            rhs[:, :1] = rhs[:, :1] + sf_t * t_top
            rhs[:, -1:] = rhs[:, -1:] + sf_b * t_bt
            next_temp = thomas_solve(a, b, c, rhs).clamp(-25.0, 30.0)
            if budget is not None:
                dH = next_temp - T_cur + L_lat * (torch.sigmoid(next_temp / eps_m)-sig)
                changes[:,k] += (dH * dx).sum(1)
                inputs[:,k] += (sf_t*(t_top-next_temp[:,:1])+sf_b*(t_bt-next_temp[:,-1:])
                                +dt_sub*(dx*src).sum(1,keepdim=True))[:,0]
            T_cur = next_temp

        hist[:, k] = F.interpolate(T_cur.unsqueeze(1), size=nz_out, mode="linear", align_corners=True).squeeze(1)

    if budget is not None:
        residual = changes-inputs
        budget.update(enthalpy_change=changes.cpu().numpy(),net_supplied_heat=inputs.cpu().numpy(),
                      closure_error=residual.cpu().numpy())
    return hist.cpu().numpy()


def summarize_enthalpy(budget):
    return {"mean_daily_enthalpy_change":float(budget["enthalpy_change"].mean()),
            "mean_daily_net_supplied_heat":float(budget["net_supplied_heat"].mean()),
            "daily_closure_rmse":float(np.mean(budget["closure_error"]**2)**.5),
            "max_abs_daily_closure_error":float(np.abs(budget["closure_error"]).max())}


class CoarseStefanSolver(nn.Module):
    """Misspecified Single-Phase Effective-Conduction Conservative 1D Physics Prior (4 global params).
    Strictly conserves energy via implicit FV Thomas solve, but ignores latent heat plateau & k_sol != k_liq jump!
    """

    def __init__(self, nz: int = 32):
        super().__init__()
        self.nz = nz
        self.log_keff = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_htop = nn.Parameter(torch.tensor(math.log(2.5)))
        self.log_hbot = nn.Parameter(torch.tensor(math.log(1.2)))
        self.log_qsrc = nn.Parameter(torch.tensor(math.log(0.4)))

    def simulate(self, raw: Dict[str, np.ndarray], device=None) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.log_keff.device
        N_sys, n_steps = raw["T_bc"].shape
        dt = 0.08
        nz = self.nz

        L_slab = torch.tensor(raw["L_slab"], device=dev).unsqueeze(1)
        k_avg = 0.5 * (torch.tensor(raw["k_sol"], device=dev) + torch.tensor(raw["k_liq"], device=dev)).unsqueeze(1)
        L_lat = torch.tensor(raw["L_lat"], device=dev).unsqueeze(1)
        T_bc = torch.tensor(raw["T_bc"], device=dev)
        Q_in = torch.tensor(raw["Q_in"], device=dev)
        T_bot = torch.tensor(raw["T_bot"], device=dev)

        dx = L_slab / nz
        # Crude global effective heat capacity c_eff = 1 + 0.12 * L_lat (misspecified smears latent heat uniformly!)
        c_eff = 1.0 + 0.12 * L_lat
        k_eff = k_avg * torch.exp(self.log_keff.clamp(-1.5, 1.5))
        h_top = torch.exp(self.log_htop.clamp(-1.5, 2.0))
        h_bot = torch.exp(self.log_hbot.clamp(-1.5, 2.0))
        c_q = torch.exp(self.log_qsrc.clamp(-2.0, 1.5))

        s_c = torch.linspace(0.5 / nz, 1.0 - 0.5 / nz, nz, device=dev).view(1, -1)
        pen = torch.exp(-3.0 * s_c)
        pen = pen / pen.mean(dim=-1, keepdim=True)

        u = torch.tensor(raw["t_mean"], device=dev).unsqueeze(1).repeat(1, nz)
        zeros1 = torch.zeros((N_sys, 1), device=dev)
        G_val = (dt * k_eff / (c_eff * dx * dx)).expand(N_sys, nz - 1)
        a = torch.cat([zeros1, -G_val], dim=1)
        c = torch.cat([-G_val, zeros1], dim=1)
        b_base = torch.ones((N_sys, nz), device=dev) + F.pad(G_val, (0, 1)) + F.pad(G_val, (1, 0))
        sf_t = dt * h_top / (c_eff * dx)
        sf_b = dt * h_bot / (c_eff * dx)
        b = b_base.clone()
        b[:, :1] = b[:, :1] + sf_t
        b[:, -1:] = b[:, -1:] + sf_b

        u_hist = []
        for k in range(n_steps):
            t_top = T_bc[:, k:k + 1]
            t_bt = T_bot[:, k:k + 1]
            q_k = Q_in[:, k:k + 1]
            rhs = u + (dt * c_q / c_eff) * q_k * pen
            rhs[:, :1] = rhs[:, :1] + sf_t * t_top
            rhs[:, -1:] = rhs[:, -1:] + sf_b * t_bt
            u = thomas_solve(a, b, c, rhs).clamp(-25.0, 30.0)
            if u.requires_grad and (k + 1) % 32 == 0:
                u = u.detach()
            u_hist.append(u)

        u_all = torch.stack(u_hist, dim=1)  # (B, T, Nz)
        # 6 trajectory phase/gradient invariants
        du_span = u_all[:, :, 0] - u_all[:, :, -1]
        u_mean = u_all.mean(dim=-1)
        u_m_l4 = F.pad(u_mean[:, :-4], (4, 0), mode="replicate")
        u_m_l10 = F.pad(u_mean[:, :-10], (10, 0), mode="replicate")
        frac_pos = (u_all > 0.0).float().mean(dim=-1)
        cross_zero = ((u_all.max(dim=-1).values > 0.0) & (u_all.min(dim=-1).values < 0.0)).float()
        hyst6 = torch.stack([
            du_span / 10.0,
            u_mean / 10.0,
            (u_mean - u_m_l4) / 3.0,
            (u_mean - u_m_l10) / 5.0,
            frac_pos * 2.0 - 1.0,
            cross_zero,
        ], dim=-1)
        return u_all, hyst6


def fit_coarse_stefan(raw_train: Dict[str, np.ndarray], u_true_train: np.ndarray,
                      eval_start: int, n_steps: int = 18, lr: float = 0.12, device=None) -> CoarseStefanSolver:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    solver = CoarseStefanSolver(nz=32).to(dev)
    opt = torch.optim.Adam(solver.parameters(), lr=lr)
    sub = np.arange(min(len(u_true_train), 48))
    raw_sub = {k: v[sub] for k, v in raw_train.items()}
    y_sub = torch.tensor(u_true_train[sub, eval_start:], device=dev, dtype=torch.float32)
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        u_p, _ = solver.simulate(raw_sub, device=dev)
        loss = F.smooth_l1_loss(u_p[:, eval_start:], y_sub, beta=1.0)
        loss.backward()
        opt.step()
    return solver


def _pack_phys_grid(u_phys: np.ndarray) -> np.ndarray:
    B, T, Nz = u_phys.shape
    grad = np.gradient(u_phys, 1.0 / (Nz - 1), axis=-1)
    peak = (np.argmax(np.abs(grad), axis=-1, keepdims=True).astype(np.float32) / (Nz - 1))
    # Phase indicator channel: smooth sign around T_m = 0
    phase_ind = np.tanh(u_phys / 1.5)
    return np.stack([
        u_phys,
        np.clip(grad / 25.0, -3.0, 3.0),
        np.broadcast_to(peak, (B, T, Nz)),
        phase_ind,
    ], axis=-1).astype(np.float32)


def build_benchmark2_stefan(
    n_train: int = 120, n_val: int = 30, n_id: int = 50, n_ood: int = 50,
    n_steps: int = 220, seq_len: int = 48, eval_stride: int = 2,
    k_sparse: int = 12, k_folds_cf: int = 4, seed: int = 202, device=None, test_seed: int | None = None,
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
        forc, st, raw_p = _generate_stefan_forcing(n_s, n_steps, ood=ood_f, seed=sd)
        budget = {}
        u_true = _simulate_true_stefan(raw_p, nz_out=32, device=dev,budget=budget)
        splits_raw[sname] = dict(forcing=forc, static=st, raw=raw_p, u_true=u_true,budget=budget)

    # Strict K-Fold Cross-Fitted Coarse Physics Prior
    u_phys_tr_cf = np.zeros_like(splits_raw["train"]["u_true"])
    hyst_tr_cf = np.zeros((n_train, n_steps, 6), dtype=np.float32)
    fold_ids = np.arange(n_train) % k_folds_cf
    for kf in range(k_folds_cf):
        tr_idx = np.flatnonzero(fold_ids != kf)
        ho_idx = np.flatnonzero(fold_ids == kf)
        slv_k = fit_coarse_stefan({k: v[tr_idx] for k, v in splits_raw["train"]["raw"].items()},
                                  splits_raw["train"]["u_true"][tr_idx], eval_start, device=dev)
        with torch.no_grad():
            up, hy = slv_k.simulate({k: v[ho_idx] for k, v in splits_raw["train"]["raw"].items()}, device=dev)
        u_phys_tr_cf[ho_idx] = up.cpu().numpy()
        hyst_tr_cf[ho_idx] = hy.cpu().numpy()

    slv_full = fit_coarse_stefan(splits_raw["train"]["raw"], splits_raw["train"]["u_true"], eval_start, device=dev)
    splits_raw["train"]["u_phys"] = u_phys_tr_cf
    splits_raw["train"]["hyst"] = hyst_tr_cf
    for sname in ("val", "test_id", "test_ood"):
        with torch.no_grad():
            up, hy = slv_full.simulate(splits_raw[sname]["raw"], device=dev)
        splits_raw[sname]["u_phys"] = up.cpu().numpy()
        splits_raw[sname]["hyst"] = hy.cpu().numpy()

    t_eval = np.arange(eval_start, n_steps, eval_stride, dtype=np.int32)
    osc_col, osc_str = 1.6, 2.8

    dataset = {
        "meta": {
            "name": "Bench2_TwoPhaseStefan",
            "forcing_ch": 6, "static_dim": 7, "support_dim": 13,
            "phys_ch": 4, "hyst_dim": 6, "seq_len": seq_len, "nz": 32,
            "u_scale": 10.0, "u_shift": 0.0, "M_mean": 12.0, "M_shape": 14.0,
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
        sq, yq, mq = make_sparse_queries(u_tr_e, k_sparse=k_sparse, seed=seed + zlib.crc32(sname.encode()), obs_noise=0.05 if sname == "train" else 0.0)
        dataset["meta"].setdefault("native_enthalpy_budget",{})[sname] = summarize_enthalpy(d["budget"])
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
            "enthalpy_budget": d["budget"],
            "f_liq": 1 / (1 + np.exp(-u_tr_e / 0.75)),
            "phase_iface_s": phase_interface(u_tr_e),
            **lbl,
        }
    return dataset
