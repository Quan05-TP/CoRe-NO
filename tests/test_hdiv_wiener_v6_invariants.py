"""Comprehensive fp64 Mathematical & Algorithmic Invariant Tests for Screened H(div)-Wiener (CoRe-NO v6.1).
Includes ALL Codex v6.0 adversarial counterexamples (A1, A2, A3, A4, A9, A10).
"""
import math
import torch
import pytest

from core_no.hdiv_wiener import (
    _dct2_2d,
    _idct2_2d,
    _SPD1DSolveFn,
    _SPD2DSolveFn,
    _apply_2d_spd,
    _solve_2d_pcg,
    _inv_diag_1d_spd,
    hdiv_wiener_1d,
    hdiv_wiener_2d,
    probconserv_1d,
    probconserv_2d,
    prior_probconserv_1d,
    prior_probconserv_2d,
    zalesak_box_limit_1d,
    zalesak_box_limit_2d,
    conformal_calibrate_and_eval,
    conformal_trajectory_eval,
)


def test_dct2_2d_exact_orthonormal_inverse():
    torch.manual_seed(0)
    x = torch.randn(3, 2, 16, 20, dtype=torch.float64)
    X = _dct2_2d(x)
    x_rec = _idct2_2d(X)
    assert (x_rec - x).abs().max().item() < 1e-13
    assert (X.pow(2).sum(dim=(-2, -1)) - x.pow(2).sum(dim=(-2, -1))).abs().max().item() < 1e-12


def test_a1_two_cell_sign_convention_and_kkt():
    """Exact Codex A1 2-cell check: B = +W^{-1} D^T yields identical (-2/9, +2/9) from both formulas."""
    du, psi, J, _ = hdiv_wiener_1d(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
        w=torch.tensor([[0.5, 0.5]], dtype=torch.float64),
        periodic=False,
        j0=torch.tensor([[1.0]], dtype=torch.float64),
    )
    assert (psi - torch.tensor([[4.0 / 9.0, -4.0 / 9.0]], dtype=torch.float64)).abs().max().item() < 1e-15
    assert (J - torch.tensor([[1.0 / 9.0]], dtype=torch.float64)).abs().max().item() < 1e-15
    assert (du - torch.tensor([[-2.0 / 9.0, 2.0 / 9.0]], dtype=torch.float64)).abs().max().item() < 1e-15
    assert ((-0.5 * psi) - du).abs().max().item() < 1e-15


def test_a4_singleton_n1_and_disconnected_component_limit():
    """Exact Codex A4 fixes: N=1 Neumann shape & disconnected-hole Prior-ProbConserv component projection."""
    du1, psi1, J1, pv1 = hdiv_wiener_1d(
        torch.tensor([[2.0], [-3.0]], dtype=torch.float64),
        torch.tensor([[0.5], [0.5]], dtype=torch.float64),
        torch.tensor([[1.0], [1.0]], dtype=torch.float64),
        torch.zeros((2, 0), dtype=torch.float64),
        w=torch.tensor([[1.0], [1.0]], dtype=torch.float64),
        periodic=False,
        return_post_diag=True,
    )
    assert du1.shape == (2, 1) and J1.shape == (2, 0) and pv1.shape == (2, 1)
    assert du1.abs().max().item() < 1e-15

    # Disconnected hole w = (0.5, 0, 0.5)
    w_h = torch.tensor([[0.5, 0.0, 0.5]], dtype=torch.float64)
    r_h = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    s_h = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float64)
    d_h = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)
    hd_inf, _, _, _ = hdiv_wiener_1d(r_h, s_h, d_h, torch.tensor([[1e9, 1e9]], dtype=torch.float64), w=w_h, periodic=False)
    ppc_h, _ = prior_probconserv_1d(r_h, s_h, d_h, w=w_h, periodic=False)
    pc_h, _ = probconserv_1d(r_h, s_h, w=w_h, periodic=False)
    assert hd_inf.abs().max().item() < 1e-15
    assert (ppc_h - hd_inf).abs().max().item() < 1e-15
    assert pc_h.abs().max().item() < 1e-15


def test_thm1_exact_conservation_1d_and_2d_including_holes_and_periodic():
    torch.manual_seed(1)
    N = 64
    w = torch.rand(4, N, dtype=torch.float64) + 0.1
    w[:, 12:18] = 0.0
    w[:, 48:] = 0.0
    w = w / w.sum(dim=-1, keepdim=True)
    r = torch.randn(4, N, dtype=torch.float64)
    sig = torch.rand(4, N, dtype=torch.float64) + 0.05
    du = torch.rand(4, N, dtype=torch.float64) + 0.1
    s2 = torch.rand(4, N - 1, dtype=torch.float64) * 4.0 + 0.1
    out_np, _, _, _ = hdiv_wiener_1d(r, sig, du, s2, w=w, periodic=False)
    assert (w * out_np).sum(dim=-1).abs().max().item() < 1e-15

    wp = torch.full((4, N), 1.0 / N, dtype=torch.float64)
    s2p = torch.rand(4, N, dtype=torch.float64) * 4.0 + 0.1
    out_p, _, _, _ = hdiv_wiener_1d(r, sig, du, s2p, w=wp, periodic=True)
    assert (wp * out_p).sum(dim=-1).abs().max().item() < 1e-15

    H, W = 12, 16
    w2 = torch.rand(2, H, W, dtype=torch.float64) + 0.2
    w2[:, 4:7, 5:9] = 0.0
    w2 = w2 / w2.sum(dim=(-2, -1), keepdim=True)
    r2 = torch.randn(2, H, W, dtype=torch.float64)
    sig2 = torch.rand(2, H, W, dtype=torch.float64) + 0.1
    du2 = torch.rand(2, H, W, dtype=torch.float64) + 0.2
    sx2 = torch.rand(2, H, W - 1, dtype=torch.float64) + 0.1
    sy2 = torch.rand(2, H - 1, W, dtype=torch.float64) + 0.1
    out2_n, _, _, _ = hdiv_wiener_2d(r2, sig2, du2, sx2, sy2, w=w2, periodic=False)
    assert (w2 * out2_n).sum(dim=(-2, -1)).abs().max().item() < 1e-14

    w2p = torch.full((2, H, W), 1.0 / (H * W), dtype=torch.float64)
    sx2p = torch.rand(2, H, W, dtype=torch.float64) + 0.1
    sy2p = torch.rand(2, H, W, dtype=torch.float64) + 0.1
    out2_p, _, _, _ = hdiv_wiener_2d(r2, sig2, du2, sx2p, sy2p, w=w2p, periodic=True)
    assert (w2p * out2_p).sum(dim=(-2, -1)).abs().max().item() < 1e-14


def test_thm2_probconserv_limit_and_mass_teleportation_cure():
    torch.manual_seed(2)
    N = 32
    w = torch.full((2, N), 1.0 / N, dtype=torch.float64)
    r = torch.randn(2, N, dtype=torch.float64)
    sig = torch.rand(2, N, dtype=torch.float64) + 0.1
    pc, _ = probconserv_1d(r, sig, w=w, periodic=True)
    lim, _, _, _ = hdiv_wiener_1d(r, sig, torch.full_like(r, 1e8), torch.full((2, N), 1e8, dtype=torch.float64), w=w, periodic=True)
    assert (lim - pc).abs().max().item() < 1e-5

    du = torch.rand(2, N, dtype=torch.float64) + 0.2
    ppc, _ = prior_probconserv_1d(r, sig, du, w=w, periodic=True)
    lim_ppc, _, _, _ = hdiv_wiener_1d(r, sig, du, torch.full((2, N), 1e8, dtype=torch.float64), w=w, periodic=True)
    assert (lim_ppc - ppc).abs().max().item() < 1e-5

    Nl = 256
    x = torch.linspace(0, 1, Nl, dtype=torch.float64)
    wl = torch.full((1, Nl), 1.0 / Nl, dtype=torch.float64)
    sig_l = (0.05 + torch.exp(-0.5 * ((x - 0.15) / 0.03) ** 2) + torch.exp(-0.5 * ((x - 0.85) / 0.03) ** 2)).unsqueeze(0)
    r_err = torch.exp(-0.5 * ((x - 0.15) / 0.02) ** 2).unsqueeze(0)
    pc_l, _ = probconserv_1d(r_err, sig_l, w=wl)
    hd_l, _, _, _ = hdiv_wiener_1d(r_err, sig_l, torch.ones_like(r_err), torch.full((1, Nl - 1), 0.002 * Nl, dtype=torch.float64), w=wl, periodic=False)
    right = (x > 0.70) & (x < 0.99)
    assert hd_l[0, right].pow(2).mean().sqrt().item() < 0.02 * pc_l[0, right].pow(2).mean().sqrt().item()


def test_thm3_a2_exact_posterior_takahasi_coord_units_and_loewner_order():
    torch.manual_seed(3)
    for periodic in (False, True):
        N = 20
        wt = torch.rand(N, dtype=torch.float64) + 0.2
        wt = wt / wt.sum()
        sig = torch.rand(N, dtype=torch.float64) + 0.1
        du = torch.rand(N, dtype=torch.float64) + 0.2
        seff = (du * sig) / (du + sig)
        n_e = N if periodic else N - 1
        s2 = torch.rand(n_e, dtype=torch.float64) + 0.1
        D = torch.zeros(n_e, N, dtype=torch.float64)
        for i in range(n_e):
            D[i, i] = -1.0
            D[i, (i + 1) % N] = 1.0
        M = torch.diag(wt * seff) + D.T @ torch.diag(s2) @ D
        M_inv = torch.linalg.inv(M)
        d_tak = _inv_diag_1d_spd((wt * seff).unsqueeze(0), s2.unsqueeze(0), periodic=periodic)[0]
        assert (d_tak - torch.diag(M_inv)).abs().max().item() < 1e-13

        Sigma_post_coord = torch.diag(seff / wt) - torch.diag(seff) @ M_inv @ torch.diag(seff)
        # Exact conservation nullspace: 1^T W Sigma_post W 1 = 0!
        assert abs(float((wt @ Sigma_post_coord @ wt).item())) < 1e-15

        _, _, _, pv_coord = hdiv_wiener_1d(
            torch.zeros(1, N, dtype=torch.float64), sig.unsqueeze(0), du.unsqueeze(0),
            s2.unsqueeze(0), w=wt.unsqueeze(0), periodic=periodic, return_post_diag=True, coord_post_units=True,
        )
        _, _, _, pv_dens = hdiv_wiener_1d(
            torch.zeros(1, N, dtype=torch.float64), sig.unsqueeze(0), du.unsqueeze(0),
            s2.unsqueeze(0), w=wt.unsqueeze(0), periodic=periodic, return_post_diag=True, coord_post_units=False,
        )
        assert (pv_coord[0] - torch.diag(Sigma_post_coord)).abs().max().item() < 1e-12
        assert (wt * pv_coord[0] - pv_dens[0]).abs().max().item() < 1e-14

        _, pc_var = probconserv_1d(torch.zeros(1, N, dtype=torch.float64), sig.unsqueeze(0), w=wt.unsqueeze(0), periodic=periodic, return_post_diag=True)
        assert (pv_dens <= pc_var + 1e-12).all()
        assert (pc_var <= sig.unsqueeze(0) + 1e-12).all()


def test_thm4_a3_heterogeneous_bounds_and_periodic_nyquist():
    # Exact Codex A3 heterogeneous counterexample
    w = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    r = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    sig = torch.tensor([[1.0, 100.0]], dtype=torch.float64)
    du = torch.tensor([[10.0, 10.0]], dtype=torch.float64)
    ds = torch.tensor([[100.0]], dtype=torch.float64)
    d, _, _, _ = hdiv_wiener_1d(r, sig, du, ds, w=w, periodic=False)
    seff = (du * sig) / (du + sig)
    lam = du / (du + sig)
    lhs_e = (w * d.square() / seff).sum().sqrt().item()
    rhs_e = (w * (lam * r).square() / seff).sum().sqrt().item()
    assert lhs_e <= rhs_e + 1e-14
    assert (w * d.square()).sum().sqrt().item() <= math.sqrt(float(du.max().item())) * rhs_e + 1e-14

    # Even periodic Nyquist sweep (exact eig_max = 4*N^2)
    for N in (64, 256, 1024):
        wn = torch.full((1, N), 1.0 / N, dtype=torch.float64)
        r_nyq = ((-1.0) ** torch.arange(N, dtype=torch.float64)).unsqueeze(0)
        sig_ood = torch.full((1, N), 1e4, dtype=torch.float64)
        du_n = torch.full((1, N), 1.0, dtype=torch.float64)
        s2_n = torch.full((1, N), 0.1 * N, dtype=torch.float64)
        u_hd, _, _, _ = hdiv_wiener_1d(r_nyq, sig_ood, du_n, s2_n, w=wn, periodic=True)
        assert (wn * u_hd.pow(2)).sum().sqrt().item() <= 1.0001e-4


def test_thm5_second_order_continuous_convergence_primal_and_dual():
    kappa, du, sig = 0.05, 1.0, 0.5
    seff = (du * sig) / (du + sig)
    lam = du / (du + sig)
    eig_c = (2.0 * math.pi) ** 2
    mu_c = (du * kappa * eig_c) / (du + kappa * eig_c)
    a_c = mu_c / (sig + mu_c)
    psi_c = lam / (seff + kappa * eig_c)
    errs_u, errs_p = [], []
    for N in (32, 64, 128, 256):
        x = (torch.arange(N, dtype=torch.float64) + 0.5) / N
        w = torch.full((1, N), 1.0 / N, dtype=torch.float64)
        r = torch.cos(2.0 * math.pi * x).unsqueeze(0)
        u, psi, _, _ = hdiv_wiener_1d(r, torch.full_like(r, sig), torch.full_like(r, du),
                                      torch.full((1, N - 1), kappa * N, dtype=torch.float64), w=w, periodic=False)
        errs_u.append((w * (u - a_c * r).pow(2)).sum().sqrt().item())
        errs_p.append((w * (psi - psi_c * r).pow(2)).sum().sqrt().item())
    for i in range(1, len(errs_u)):
        assert 1.98 < math.log2(errs_u[i - 1] / errs_u[i]) < 2.02
        assert 1.98 < math.log2(errs_p[i - 1] / errs_p[i]) < 2.02


def test_a10_batched_2d_pcg_heterogeneous_rhs_scale_1e15():
    """Exact Codex A10 counterexamples: 16x16 (seed 24) + 32x32 & 64x64 (seed 6) with 10^15 RHS scale + 10^7 contrast."""
    g = torch.Generator().manual_seed(24)
    dn = torch.ones((2, 16, 16), dtype=torch.float64) * 1e-2
    sx = torch.ones((2, 16, 16), dtype=torch.float64)
    sy = torch.ones((2, 16, 16), dtype=torch.float64)
    sx[1] = torch.exp(4.0 * torch.randn((16, 16), generator=g, dtype=torch.float64))
    sy[1] = torch.exp(4.0 * torch.randn((16, 16), generator=g, dtype=torch.float64))
    rhs = torch.randn((2, 16, 16), generator=g, dtype=torch.float64)
    rhs[0] *= 1e15
    sol = _solve_2d_pcg(dn, sx, sy, rhs, periodic=True, tol=1e-8, max_iter=600)
    res = _apply_2d_spd(sol, dn, sx, sy, periodic=True) - rhs
    for b in range(2):
        assert (res[b].norm() / rhs[b].norm()).item() <= 1e-8

    # Codex v6.1/v6.2 32^2, 64^2, 65^2, and 128^2 exact 10^7 lognormal contrast + 10^15 RHS ratio (seed 6)
    from core_no.hdiv_wiener import _LAST_PCG_STATS
    for Gsz in (32, 64, 65, 128):
        g6 = torch.Generator().manual_seed(6)
        dn6 = torch.ones((2, Gsz, Gsz), dtype=torch.float64) * 1e-2
        sx6 = torch.ones((2, Gsz, Gsz), dtype=torch.float64)
        sy6 = torch.ones((2, Gsz, Gsz), dtype=torch.float64)
        lx = torch.randn((Gsz, Gsz), generator=g6, dtype=torch.float64)
        ly = torch.randn((Gsz, Gsz), generator=g6, dtype=torch.float64)
        lx = (lx - lx.min()) / (lx.max() - lx.min()) * math.log(1e7)
        ly = (ly - ly.min()) / (ly.max() - ly.min()) * math.log(1e7)
        sx6[1], sy6[1] = torch.exp(lx), torch.exp(ly)
        rhs6 = torch.randn((2, Gsz, Gsz), generator=g6, dtype=torch.float64)
        rhs6[0] *= 1e15 / max(float(rhs6[0].norm() / rhs6[1].norm()), 1e-30)
        sol6 = _solve_2d_pcg(dn6, sx6, sy6, rhs6, periodic=True, tol=1e-13, max_iter=600)
        assert _LAST_PCG_STATS["all_converged"] is True
        res6 = _apply_2d_spd(sol6, dn6, sx6, sy6, periodic=True) - rhs6
        for b in range(2):
            assert (res6[b].norm() / rhs6[b].norm()).item() <= 1e-9
        # Verify 1e-35 tiny RHS scaling invariance on 32x32 (never returns 0 with false all_converged!)
        if Gsz == 32:
            rhs_tiny = rhs6 * 1e-35
            sol_tiny = _solve_2d_pcg(dn6, sx6, sy6, rhs_tiny, periodic=True, tol=1e-13, max_iter=600)
            assert _LAST_PCG_STATS["all_converged"] is True
            res_tiny = _apply_2d_spd(sol_tiny, dn6, sx6, sy6, periodic=True) - rhs_tiny
            for b in range(2):
                assert (res_tiny[b].norm() / rhs_tiny[b].norm()).item() <= 2e-10
            # Verify subnormal 1e-310 periodic 8x8 RHS solves accurately (no 0.9955 false convergence!)
            dn_s = torch.full((1, 8, 8), 0.5 / 64.0, dtype=torch.float64)
            s_s = torch.full((1, 8, 8), 0.2, dtype=torch.float64)
            rhs_s = torch.full((1, 8, 8), 1e-310, dtype=torch.float64)
            sol_s = _solve_2d_pcg(dn_s, s_s, s_s, rhs_s, periodic=True, tol=1e-13, max_iter=600)
            assert _LAST_PCG_STATS["all_converged"] is True and _LAST_PCG_STATS["max_rel_resid"] <= 1e-12
            # Verify 2e9 contrast 32x32 post-rescale certification (returned x ALWAYS satisfies <= 1e-8 or raises!)
            lx9 = (lx - lx.min()) / (lx.max() - lx.min()) * math.log(2e9)
            ly9 = (ly - ly.min()) / (ly.max() - ly.min()) * math.log(2e9)
            sx9, sy9 = sx6.clone(), sy6.clone()
            sx9[1], sy9[1] = torch.exp(lx9), torch.exp(ly9)
            try:
                sol9 = _solve_2d_pcg(dn6, sx9, sy9, rhs6, periodic=True, tol=1e-13, max_iter=600)
                res9 = _apply_2d_spd(sol9, dn6, sx9, sy9, periodic=True) - rhs6
                assert _LAST_PCG_STATS["all_converged"] is True
                assert max((res9[b].norm() / rhs6[b].norm()).item() for b in range(2)) <= 1e-8
            except RuntimeError:
                assert _LAST_PCG_STATS["all_converged"] is False
            # Verify 2D Neumann 1x1 singleton (no IndexError on empty face tensors, exact 0.0!)
            du_n1, _, _, pv_n1 = hdiv_wiener_2d(
                torch.tensor([[[1.7]]], dtype=torch.float64), torch.tensor([[[0.1]]], dtype=torch.float64),
                torch.tensor([[[0.9]]], dtype=torch.float64), torch.zeros((1, 1, 0), dtype=torch.float64),
                torch.zeros((1, 0, 1), dtype=torch.float64), w=torch.tensor([[[1.0]]], dtype=torch.float64),
                periodic=False, return_post_diag=True,
            )
            assert float(du_n1.abs().max().item()) == 0.0 and float(pv_n1.abs().max().item()) == 0.0


def test_a4_2d_disconnected_holes_component_wise_pc_and_ppc():
    """Exact Codex v6.1 A4 2D test: 2x3 grid with inactive middle column and +1/-1 residuals."""
    r = torch.tensor([[[1.0, 0.0, -1.0], [1.0, 0.0, -1.0]]], dtype=torch.float64)
    sig = torch.ones_like(r)
    du = torch.ones_like(r)
    w = torch.tensor([[[0.25, 0.0, 0.25], [0.25, 0.0, 0.25]]], dtype=torch.float64)
    du_hd, _, _, _ = hdiv_wiener_2d(
        r, sig, du, torch.full((1, 2, 2), 1e4, dtype=torch.float64),
        torch.full((1, 1, 3), 1e4, dtype=torch.float64), w=w, periodic=False,
    )
    du_pc, _ = probconserv_2d(r, sig, w=w, periodic=False)
    du_ppc, _ = prior_probconserv_2d(r, sig, du, w=w, periodic=False)
    assert du_hd.abs().max().item() < 1e-14
    assert du_pc.abs().max().item() < 1e-14
    assert du_ppc.abs().max().item() < 1e-14


def test_a2_singleton_n1_exact_zero_density_variance():
    """Closed singleton N=1 MUST return exact 0.0 posterior variance across 324 positive (sigma2, du) pairs (zero roundoff!)."""
    vals = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.3, 2.0, 3.7, 10.0, 33.3, 1e2, 1e4]
    for sv in vals:
        for du_v in vals:
            _, _, _, pv_d = hdiv_wiener_1d(
                torch.tensor([[1.7]], dtype=torch.float64), torch.tensor([[sv]], dtype=torch.float64),
                torch.tensor([[du_v]], dtype=torch.float64), torch.zeros((1, 0), dtype=torch.float64),
                w=torch.tensor([[1.0]], dtype=torch.float64), periodic=False, return_post_diag=True, coord_post_units=False,
            )
            _, _, _, pv_c = hdiv_wiener_1d(
                torch.tensor([[1.7]], dtype=torch.float64), torch.tensor([[sv]], dtype=torch.float64),
                torch.tensor([[du_v]], dtype=torch.float64), torch.zeros((1, 0), dtype=torch.float64),
                w=torch.tensor([[1.0]], dtype=torch.float64), periodic=False, return_post_diag=True, coord_post_units=True,
            )
            assert float(pv_d.item()) == 0.0 and float(pv_c.item()) == 0.0


def test_implicit_adjoint_gradcheck_1d_and_2d():
    torch.manual_seed(4)
    dn1 = (torch.rand(2, 8, dtype=torch.float64) + 0.5).requires_grad_(True)
    se1 = (torch.rand(2, 7, dtype=torch.float64) + 0.2).requires_grad_(True)
    rhs1 = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b, c: _SPD1DSolveFn.apply(a, b, c, False), (dn1, se1, rhs1), eps=1e-6, atol=1e-8)

    se1p = (torch.rand(2, 8, dtype=torch.float64) + 0.2).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a, b, c: _SPD1DSolveFn.apply(a, b, c, True), (dn1, se1p, rhs1), eps=1e-6, atol=1e-8)

    dn2 = (torch.rand(2, 5, 6, dtype=torch.float64) + 0.5).requires_grad_(True)
    sx2 = (torch.rand(2, 5, 5, dtype=torch.float64) + 0.2).requires_grad_(True)
    sy2 = (torch.rand(2, 4, 6, dtype=torch.float64) + 0.2).requires_grad_(True)
    rhs2 = torch.randn(2, 5, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b, c, d: _SPD2DSolveFn.apply(a, b, c, d, False, 1e-13, 200), (dn2, sx2, sy2, rhs2), eps=1e-6, atol=1e-7)

    sx2p = (torch.rand(2, 5, 6, dtype=torch.float64) + 0.2).requires_grad_(True)
    sy2p = (torch.rand(2, 5, 6, dtype=torch.float64) + 0.2).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a, b, c, d: _SPD2DSolveFn.apply(a, b, c, d, True, 1e-13, 200), (dn2, sx2p, sy2p, rhs2), eps=1e-6, atol=1e-7)


def test_zalesak_admissibility_1d_and_2d():
    torch.manual_seed(5)
    p1 = torch.rand(3, 32, dtype=torch.float64) * 0.8 + 0.1
    J1 = torch.randn(3, 31, dtype=torch.float64) * 0.5
    u1 = zalesak_box_limit_1d(p1, J1, u_min=0.0, u_max=1.0, periodic=False)
    assert u1.min().item() >= -1e-15 and u1.max().item() <= 1.0 + 1e-15
    assert (u1 - p1).mean(dim=-1).abs().max().item() < 1e-15

    p2 = torch.rand(2, 10, 12, dtype=torch.float64) * 0.8 + 0.1
    jx2 = torch.randn(2, 10, 11, dtype=torch.float64) * 0.5
    jy2 = torch.randn(2, 9, 12, dtype=torch.float64) * 0.5
    u2 = zalesak_box_limit_2d(p2, jx2, jy2, u_min=0.0, u_max=1.0, periodic=False)
    assert u2.min().item() >= -1e-15 and u2.max().item() <= 1.0 + 1e-15
    assert (u2 - p2).mean(dim=(-2, -1)).abs().max().item() < 1e-15


def test_a9_conformal_pointwise_and_exchangeable_trajectory_validity():
    torch.manual_seed(6)
    cal_err = torch.randn(500, 32, dtype=torch.float64) * 0.4
    cal_var = torch.full_like(cal_err, 0.16)
    test_err = torch.randn(500, 32, dtype=torch.float64) * 0.4
    test_var = torch.full_like(test_err, 0.16)
    res_pw = conformal_calibrate_and_eval(cal_err, cal_var, test_err, test_var, alpha=0.10)
    assert res_pw["valid"] and 0.88 <= res_pw["empirical_coverage"] <= 0.92
    res_tr = conformal_trajectory_eval(cal_err, cal_var, test_err, test_var, alpha=0.10)
    assert res_tr["valid"] and 0.85 <= res_tr["rms_coverage"] <= 0.95 and 0.85 <= res_tr["linf_coverage"] <= 0.95
    # Under-powered calibration sets n_cal=4 and n_cal=0 MUST return valid=False, q_hat=None (never raise!)
    res_small = conformal_trajectory_eval(cal_err[:4], cal_var[:4], test_err[:20], test_var[:20], alpha=0.10)
    res_zero = conformal_trajectory_eval(cal_err[:0], cal_var[:0], test_err[:20], test_var[:20], alpha=0.10)
    assert res_small["valid"] is False and res_small["rms_q_hat"] is None and res_small["linf_q_hat"] is None
    assert res_zero["valid"] is False and res_zero["rms_q_hat"] is None and res_zero["linf_q_hat"] is None
