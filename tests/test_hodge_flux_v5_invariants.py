"""Strict fp64 unit tests for CoRe-NO v5.0 Hodge-Transport Conservative Flux primitives
(Theorems 1, 2a, 2b, 3, and Proposition 1).
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_no.models import bounded_simplex_grid
from core_no.hodge_flux import (
    dct1_ortho,
    idct1_ortho,
    dct2_ortho,
    idct2_ortho,
    hodge_flux_1d,
    div_flux_1d,
    prolong_flux_1d,
    hodge_flux_2d,
    prolong_hodge_flux_2d,
    div_flux_2d,
    conservative_transport_flux_1d,
    conservative_transport_flux_2d,
    conservative_upsample_2d,
    post_saturation_centered_epinet,
    spatial_flux_trust_1d,
    spatial_flux_trust_2d,
    LocalStateMahalanobisGate,
)


def test_exact_dct_idct_1d_and_2d():
    """Verify exact orthonormal Type-II DCT/IDCT for even and odd sizes to < 1e-13 in fp64."""
    torch.manual_seed(101)
    for N in (15, 16, 32, 33, 64, 128):
        x = torch.randn(3, N, dtype=torch.float64)
        X = dct1_ortho(x)
        rec = idct1_ortho(X)
        assert (rec - x).abs().max().item() < 1e-13, f"DCT1 round-trip failed for N={N}"
        # Parseval/orthonormality: ||X||_2 == ||x||_2
        assert (X.square().sum(-1) - x.square().sum(-1)).abs().max().item() < 1e-12

    x2 = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    X2 = dct2_ortho(x2)
    rec2 = idct2_ortho(X2)
    assert (rec2 - x2).abs().max().item() < 1e-13
    assert (X2.square().sum((-2, -1)) - x2.square().sum((-2, -1))).abs().max().item() < 1e-11


def test_hodge_flux_1d_inversion_and_arbitrary_spatial_trust_conservation():
    """Verify Theorem 3 (1D):
      1. Exact Hodge inversion -div_w(H(r)) == r - <r,1>_w to < 1e-13 on uniform, periodic,
         and non-uniform masked lake quadrature weights (with dead nodes w_i == 0).
      2. Exact conservation <u, 1>_w == <p, 1>_w to < 1e-14 under ARBITRARY spatially-varying
         nonlinear trust field Lambda_face(s) in [0, 1] on BOTH coarse (64) and fine (1024) grids!
    """
    torch.manual_seed(202)
    B, N = 4, 64
    p = torch.randn(B, N, dtype=torch.float64) * 3.0 - 0.5
    r = torch.randn(B, N, dtype=torch.float64) * 2.0

    # (a) Uniform non-periodic + Periodic T^1
    w_unif = torch.full((B, N), 1.0 / N, dtype=torch.float64)
    for periodic in (False, True):
        J = hodge_flux_1d(r, w_unif, periodic=periodic)
        r_zero = r - (r * w_unif).sum(-1, keepdim=True)
        rec = div_flux_1d(J, w_unif)
        assert (rec - r_zero).abs().max().item() < 1e-13, f"1D Hodge inversion failed (periodic={periodic})"

        # Arbitrary random nonlinear spatially-varying trust field in [0, 1]!
        Lam = torch.rand(B, N + 1, dtype=torch.float64)
        if periodic:
            Lam[:, -1] = Lam[:, 0]
        u = p + div_flux_1d(Lam * J, w_unif)
        mom_err = ((u * w_unif).sum(-1) - (p * w_unif).sum(-1)).abs().max().item()
        assert mom_err < 1e-14, f"1D spatial-trust conservation failed: {mom_err}"

        # Zero-shot super-resolution 64 -> 1024 with arbitrary spatial trust on 1024 faces!
        Nf = 1024
        w_f = torch.full((B, Nf), 1.0 / Nf, dtype=torch.float64)
        J_f = prolong_flux_1d(J, Nf)
        Lam_f = torch.rand(B, Nf + 1, dtype=torch.float64)
        if periodic:
            Lam_f[:, -1] = Lam_f[:, 0]
        p_f = p.repeat_interleave(Nf // N, dim=-1)
        u_f = p_f + div_flux_1d(Lam_f * J_f, w_f)
        mom_err_f = ((u_f * w_f).sum(-1) - (p * w_unif).sum(-1)).abs().max().item()
        assert mom_err_f < 1e-14, f"1D 64->1024 conservation failed: {mom_err_f}"

    # (b) Non-uniform masked lake quadrature with dead bottom nodes (w_i == 0)
    w_lake = torch.rand(B, 32, dtype=torch.float64) + 0.05
    w_lake[0, 20:] = 0.0
    w_lake[1, 14:] = 0.0
    w_lake = w_lake / w_lake.sum(-1, keepdim=True)
    p_l = torch.randn(B, 32, dtype=torch.float64) + 12.0
    r_l = torch.randn(B, 32, dtype=torch.float64)
    J_l = hodge_flux_1d(r_l, w_lake, periodic=False)
    active = w_lake > 1e-12
    r_l_zero = r_l - (r_l * w_lake).sum(-1, keepdim=True)
    rec_l = div_flux_1d(J_l, w_lake)
    assert ((rec_l - r_l_zero)[active]).abs().max().item() < 1e-13
    Lam_l = torch.rand(B, 33, dtype=torch.float64)
    u_l = p_l + div_flux_1d(Lam_l * J_l, w_lake)
    assert ((u_l * w_lake).sum(-1) - (p_l * w_lake).sum(-1)).abs().max().item() < 1e-14


def test_hodge_flux_2d_inversion_conservation_and_superres():
    """Verify Theorem 3 (2D):
      1. Exact 2D Neumann DCT-II & Periodic FFT Hodge inversion -div_h(Jx, Jy) == r - mean(r) to < 1e-13.
      2. Exact 2D mass conservation to < 1e-14 under ARBITRARY 2D spatial trust fields (Lam_x, Lam_y)
         on BOTH 32x32 AND zero-shot 128x128!
    """
    torch.manual_seed(303)
    B, C, H, W = 2, 2, 32, 32
    p = torch.randn(B, C, H, W, dtype=torch.float64) + 1.5
    r = torch.randn(B, C, H, W, dtype=torch.float64)

    for periodic in (False, True):
        Jx, Jy, psi_hat = hodge_flux_2d(r, periodic=periodic)
        r_zero = r - r.mean(dim=(-2, -1), keepdim=True)
        rec = div_flux_2d(Jx, Jy)
        assert (rec - r_zero).abs().max().item() < 1e-13, f"2D Hodge inversion failed (periodic={periodic})"

        Lam_x = torch.rand(B, C, H, W + 1, dtype=torch.float64)
        Lam_y = torch.rand(B, C, H + 1, W, dtype=torch.float64)
        if periodic:
            Lam_x[..., :, -1] = Lam_x[..., :, 0]
            Lam_y[..., -1, :] = Lam_y[..., 0, :]
        u = p + div_flux_2d(Lam_x * Jx, Lam_y * Jy)
        err = (u.mean(dim=(-2, -1)) - p.mean(dim=(-2, -1))).abs().max().item()
        assert err < 1e-14, f"2D 32x32 spatial-trust conservation failed: {err}"

        # Zero-shot 32x32 -> 128x128 spectral Hodge prolongation + arbitrary fine spatial trust!
        Hq, Wq = 128, 128
        Jx_f, Jy_f = prolong_hodge_flux_2d(psi_hat, Hq, Wq, periodic=periodic, out_dtype=torch.float64)
        Lam_xf = torch.rand(B, C, Hq, Wq + 1, dtype=torch.float64)
        Lam_yf = torch.rand(B, C, Hq + 1, Wq, dtype=torch.float64)
        if periodic:
            Lam_xf[..., :, -1] = Lam_xf[..., :, 0]
            Lam_yf[..., -1, :] = Lam_yf[..., 0, :]
        p_f = conservative_upsample_2d(p, Hq, Wq)
        assert (p_f.mean(dim=(-2, -1)) - p.mean(dim=(-2, -1))).abs().max().item() < 1e-14
        u_f = p_f + div_flux_2d(Lam_xf * Jx_f, Lam_yf * Jy_f)
        err_f = (u_f.mean(dim=(-2, -1)) - p.mean(dim=(-2, -1))).abs().max().item()
        assert err_f < 1e-14, f"2D 32x32->128x128 spatial-trust conservation failed: {err_f}"


def test_conservative_transport_flux_1d_and_2d_invariants():
    """Verify Theorem 1:
      1. Exact conservation (< 1e-14) under arbitrary spatial trust in 1D (non-periodic, periodic with shift, lake) & 2D.
      2. Exact constant preservation (p == c => J_trans == 0 => u == c).
      3. Exact shift equivariance (p + c => u + c).
      4. Exact locality (Phi == id => J_trans == 0, zero interpolation blur).
    """
    torch.manual_seed(404)
    B, N = 3, 64
    p = torch.randn(B, N, dtype=torch.float64) * 2.5
    w = torch.full((B, N), 1.0 / N, dtype=torch.float64)
    phi_nodes = bounded_simplex_grid(torch.randn(B, 11, dtype=torch.float64) * 1.5)
    shift = torch.tensor([[0.23], [-0.37], [0.41]], dtype=torch.float64)

    for periodic in (False, True):
        Jt = conservative_transport_flux_1d(p, w, phi_nodes, periodic=periodic, periodic_shift=shift if periodic else None)
        Lam = torch.rand(B, N + 1, dtype=torch.float64)
        if periodic:
            Lam[:, -1] = Lam[:, 0]
        u = p + div_flux_1d(Lam * Jt, w)
        assert ((u * w).sum(-1) - (p * w).sum(-1)).abs().max().item() < 1e-14

        # Exact constant preservation
        p_const = torch.full_like(p, 7.25)
        Jt_c = conservative_transport_flux_1d(p_const, w, phi_nodes, periodic=periodic, periodic_shift=shift if periodic else None)
        assert Jt_c.abs().max().item() < 1e-14

        # Exact shift equivariance
        Jt_s = conservative_transport_flux_1d(p + 11.3, w, phi_nodes, periodic=periodic, periodic_shift=shift if periodic else None)
        assert (Jt_s - Jt).abs().max().item() < 1e-13

        # Exact identity locality (zero blur!)
        id_nodes = torch.linspace(0.0, 1.0, 12, dtype=torch.float64).unsqueeze(0).expand(B, -1)
        Jt_id = conservative_transport_flux_1d(p, w, id_nodes, periodic=periodic, periodic_shift=None)
        assert Jt_id.abs().max().item() < 1e-14

    # 2D Global C1 Knothe-Rosenblatt conservative remap
    B2, C2, H2, W2 = 2, 2, 32, 32
    p2 = torch.randn(B2, C2, H2, W2, dtype=torch.float64) * 2.0 - 1.0
    xl = torch.randn(B2, 11, dtype=torch.float64) * 1.5
    yt = torch.randn(B2, 8, 11, dtype=torch.float64) * 1.5
    Jx_t, Jy_t = conservative_transport_flux_2d(p2, xl, yt)
    Lam_x = torch.rand(B2, C2, H2, W2 + 1, dtype=torch.float64)
    Lam_y = torch.rand(B2, C2, H2 + 1, W2, dtype=torch.float64)
    u2 = p2 + div_flux_2d(Lam_x * Jx_t, Lam_y * Jy_t)
    assert (u2.mean(dim=(-2, -1)) - p2.mean(dim=(-2, -1))).abs().max().item() < 1e-14

    # 2D constant preservation & shift equivariance
    Jx_c, Jy_c = conservative_transport_flux_2d(torch.full_like(p2, -4.5), xl, yt)
    assert Jx_c.abs().max().item() < 1e-14 and Jy_c.abs().max().item() < 1e-14
    Jx_s, Jy_s = conservative_transport_flux_2d(p2 + 9.0, xl, yt)
    assert (Jx_s - Jx_t).abs().max().item() < 1e-13 and (Jy_s - Jy_t).abs().max().item() < 1e-13

    # 2D zero-blur identity warp (logits == 0 -> exact identity!)
    Jx_0, Jy_0 = conservative_transport_flux_2d(p2, torch.zeros_like(xl), torch.zeros_like(yt))
    assert Jx_0.abs().max().item() < 1e-14 and Jy_0.abs().max().item() < 1e-14


def test_post_saturation_epinet_exact_zero_bias_and_spatial_dominance():
    """Verify Theorem 2a (exact zero frozen-prior bias even under 100% tanh saturation)
    and Theorem 2b (strict Harmonic-Mean Concavity Dominance Gap over global scalar shrinkage).
    """
    torch.manual_seed(505)
    # 1. Theorem 2a: extreme saturated logits (+/- 1000) -> STILL EXACT ZERO (< 1e-14) prior shift!
    base = torch.randn(4, 4, 64, dtype=torch.float64) * 500.0
    anchors = torch.tanh(torch.randn(4, 4, 64, dtype=torch.float64) * 3.0)
    probes_with, mean_with = post_saturation_centered_epinet(base, anchors, u_scale=10.0, M_shape=12.0, prior_scale=0.04)
    _, mean_without = post_saturation_centered_epinet(base, torch.zeros_like(anchors), u_scale=10.0, M_shape=12.0, prior_scale=0.04)
    assert (mean_with - mean_without).abs().max().item() < 1e-14, "Post-saturation Epinet has nonzero bias!"
    # And by linearity of Hodge solver H, mean flux is ALSO identically unbiased (< 1e-14)!
    w = torch.full((4, 64), 1.0 / 64, dtype=torch.float64)
    J_probes = hodge_flux_1d(probes_with, w[:, None].expand(-1, 4, -1), periodic=False)
    J_mean_direct = hodge_flux_1d(mean_without, w, periodic=False)
    assert (J_probes.mean(dim=1) - J_mean_direct).abs().max().item() < 1e-14

    # 2. Theorem 2b: Exact Harmonic-Mean Concavity Dominance identity
    S = torch.tensor([1.0, 1.0, 1.0, 0.2, 0.2], dtype=torch.float64)
    V = torch.tensor([0.01, 0.01, 0.01, 4.0, 4.0], dtype=torch.float64)
    g_star = S.mean() / (S.mean() + V.mean())
    lam_star = S / (S + V)
    R_global = (S.mean() * V.mean()) / (S.mean() + V.mean())
    R_local = (S * V / (S + V)).mean()
    gap_formula = ((S + V) * (lam_star - g_star).square()).mean()
    assert R_local < R_global - 0.1
    assert (R_global - R_local - gap_formula).abs().item() < 1e-15

    # 3. LocalStateMahalanobisGate fit & far-OOD uniform fallback
    lg = LocalStateMahalanobisGate(dim=3)
    fit_stats = lg.fit(torch.randn(5000, 3, dtype=torch.float64))
    assert fit_stats["local_tau_sqrt"] > 0
    exc_far = lg.excess(torch.full((2, 65, 3), 1e6, dtype=torch.float64))
    assert exc_far.min().item() > 1e5
    Lam_far, _, _ = spatial_flux_trust_1d(
        J_mean_direct[:2], J_probes[:2], torch.full((2, 1), 1e7, dtype=torch.float64),
        exc_far, torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(0.25, dtype=torch.float64), torch.tensor(0.01, dtype=torch.float64),
    )
    assert Lam_far.max().item() < 1e-10
