"""Comprehensive fp64 Mathematical & Algorithmic Invariant Tests for Screened H(div)-Wiener (CoRe-NO v6.0)."""
import math
import torch
import pytest

from core_no.hdiv_wiener import (
    _dct2_2d,
    _idct2_2d,
    _SPD1DSolveFn,
    _SPD2DSolveFn,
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
)


def test_dct2_2d_exact_orthonormal_inverse():
    torch.manual_seed(0)
    x = torch.randn(3, 2, 16, 20, dtype=torch.float64)
    X = _dct2_2d(x)
    x_rec = _idct2_2d(X)
    assert (x_rec - x).abs().max().item() < 1e-13
    # Parseval energy conservation
    assert (X.pow(2).sum(dim=(-2, -1)) - x.pow(2).sum(dim=(-2, -1))).abs().max().item() < 1e-12


def test_thm1_exact_conservation_1d_and_2d_including_holes_and_periodic():
    torch.manual_seed(1)
    # 1D exact Codex A1 counterexample: w = (0.5, 0.0, 0.5)
    w_hole = torch.tensor([[0.5, 0.0, 0.5]], dtype=torch.float64)
    r_hole = torch.tensor([[1.0, 7.0, -0.4]], dtype=torch.float64)
    du_h, _, _, _ = hdiv_wiener_1d(
        r_hole, torch.tensor([[0.2, 0.3, 0.7]], dtype=torch.float64),
        torch.tensor([[1.5, 1.0, 0.8]], dtype=torch.float64),
        torch.tensor([[2.0, 3.0]], dtype=torch.float64), w=w_hole, periodic=False,
    )
    assert (w_hole * du_h).sum().abs().item() < 1e-15

    # 1D random non-uniform + interior holes + bottom mask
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

    # 1D periodic variable coefficients
    wp = torch.full((4, N), 1.0 / N, dtype=torch.float64)
    s2p = torch.rand(4, N, dtype=torch.float64) * 4.0 + 0.1
    out_p, _, _, _ = hdiv_wiener_1d(r, sig, du, s2p, w=wp, periodic=True)
    assert (wp * out_p).sum(dim=-1).abs().max().item() < 1e-15

    # 2D Neumann with giant interior hole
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

    # 2D Periodic variable coefficients (fixes Codex A2 completely!)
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
    pc, _ = probconserv_1d(r, sig, w=w)
    # Limit (du, s2) -> 1e8 matches ProbConserv to < 1e-5
    lim, _, _, _ = hdiv_wiener_1d(r, sig, torch.full_like(r, 1e8), torch.full((2, N), 1e8, dtype=torch.float64), w=w, periodic=True)
    assert (lim - pc).abs().max().item() < 1e-5

    # Exact Prior-ProbConserv limit (s2 -> 1e8, finite du)
    du = torch.rand(2, N, dtype=torch.float64) + 0.2
    ppc, _ = prior_probconserv_1d(r, sig, du, w=w)
    lim_ppc, _, _, _ = hdiv_wiener_1d(r, sig, du, torch.full((2, N), 1e8, dtype=torch.float64), w=w, periodic=True)
    assert (lim_ppc - ppc).abs().max().item() < 1e-5

    # Mass teleportation cure: error only at x=0.15, distant wave at x=0.85
    Nl = 256
    x = torch.linspace(0, 1, Nl, dtype=torch.float64)
    wl = torch.full((1, Nl), 1.0 / Nl, dtype=torch.float64)
    sig_l = (0.05 + torch.exp(-0.5 * ((x - 0.15) / 0.03) ** 2) + torch.exp(-0.5 * ((x - 0.85) / 0.03) ** 2)).unsqueeze(0)
    r_err = torch.exp(-0.5 * ((x - 0.15) / 0.02) ** 2).unsqueeze(0)
    pc_l, _ = probconserv_1d(r_err, sig_l, w=wl)
    hd_l, _, _, _ = hdiv_wiener_1d(r_err, sig_l, torch.ones_like(r_err), torch.full((1, Nl - 1), 0.002 * Nl, dtype=torch.float64), w=wl, periodic=False)
    right = (x > 0.70) & (x < 0.99)
    assert hd_l[0, right].pow(2).mean().sqrt().item() < 0.02 * pc_l[0, right].pow(2).mean().sqrt().item()


def test_thm3_exact_posterior_takahasi_and_loewner_order():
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

        _, _, _, post_var = hdiv_wiener_1d(
            torch.zeros(1, N, dtype=torch.float64), sig.unsqueeze(0), du.unsqueeze(0),
            s2.unsqueeze(0), w=wt.unsqueeze(0), periodic=periodic, return_post_diag=True,
        )
        _, pc_var = probconserv_1d(torch.zeros(1, N, dtype=torch.float64), sig.unsqueeze(0), w=wt.unsqueeze(0), return_post_diag=True)
        # Strict pointwise posterior tightening: post_var <= pc_var <= sig!
        assert (post_var <= pc_var + 1e-12).all()
        assert (pc_var <= sig.unsqueeze(0) + 1e-12).all()


def test_thm4_resolution_independent_far_ood_fallback():
    for N in (64, 256, 1024):
        w = torch.full((1, N), 1.0 / N, dtype=torch.float64)
        r_nyq = ((-1.0) ** torch.arange(N, dtype=torch.float64)).unsqueeze(0)
        sig_ood = torch.full((1, N), 1e4, dtype=torch.float64)
        du = torch.full((1, N), 1.0, dtype=torch.float64)
        s2 = torch.full((1, N - 1), 0.1 * N, dtype=torch.float64)
        u_hd, _, _, _ = hdiv_wiener_1d(r_nyq, sig_ood, du, s2, w=w, periodic=False)
        norm_hd = (w * u_hd.pow(2)).sum().sqrt().item()
        assert norm_hd <= 1.0001e-4  # uniform O(du / sig_ood), independent of N!


def test_thm5_second_order_continuous_convergence():
    kappa, du, sig = 0.05, 1.0, 0.5
    eig_c = (2.0 * math.pi) ** 2
    mu_c = (du * kappa * eig_c) / (du + kappa * eig_c)
    a_c = mu_c / (sig + mu_c)
    errs = []
    for N in (32, 64, 128, 256):
        x = (torch.arange(N, dtype=torch.float64) + 0.5) / N
        w = torch.full((1, N), 1.0 / N, dtype=torch.float64)
        r = torch.cos(2.0 * math.pi * x).unsqueeze(0)
        u, _, _, _ = hdiv_wiener_1d(r, torch.full_like(r, sig), torch.full_like(r, du), torch.full((1, N - 1), kappa * N, dtype=torch.float64), w=w, periodic=False)
        errs.append((w * (u - a_c * r).pow(2)).sum().sqrt().item())
    for i in range(1, len(errs)):
        order = math.log2(errs[i - 1] / errs[i])
        assert 1.98 < order < 2.02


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


def test_conformal_finite_sample_coverage():
    torch.manual_seed(6)
    cal_err = torch.randn(500, 32, dtype=torch.float64) * 0.4
    cal_var = torch.full_like(cal_err, 0.16)
    test_err = torch.randn(500, 32, dtype=torch.float64) * 0.4
    test_var = torch.full_like(test_err, 0.16)
    res = conformal_calibrate_and_eval(cal_err, cal_var, test_err, test_var, alpha=0.10)
    assert 0.88 <= res["empirical_coverage"] <= 0.92
