"""Unit tests verifying exact mathematical invariants of 2D CoRe-NO v3.3 (Theorem 4 & Proposition 1)."""
from __future__ import annotations
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_no import (
    CoReNO2D,
    compute_coreno_2d_loss,
    make_model_2d,
    quadrature_weights_2d,
    triangular_diffeo_2d_grid,
    triangular_diffeo_2d_points,
    calibrate_risk,
)


def test_2d_triangular_diffeomorphism_exact_inverse_and_jacobian():
    """Verify Theorem 4: det(D Phi) > 0 a.e. (and on all non-seam interior query points)
    under extreme bf16/fp32/fp64 logits, and exact closed-form analytic inverse
    Phi^{-1}(Phi(x, y)) == (x, y) to < 1e-12 in fp64 (empirical ~5e-14).
    """
    torch.manual_seed(2026)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact analytic inverse in fp64 on arbitrary random 2D points
    B, n_knots, Kc, M = 4, 12, 8, 256
    x_logits = torch.randn(B, n_knots - 1, device=dev, dtype=torch.float64) * 3.0
    y_table = torch.randn(B, Kc, n_knots - 1, device=dev, dtype=torch.float64) * 3.0
    qx = torch.rand(B, M, device=dev, dtype=torch.float64)
    qy = torch.rand(B, M, device=dev, dtype=torch.float64)

    xi, eta = triangular_diffeo_2d_points(x_logits, y_table, qx, qy, inverse=False)
    rx, ry = triangular_diffeo_2d_points(x_logits, y_table, xi, eta, inverse=True)
    err_x = (rx - qx).abs().max().item()
    err_y = (ry - qy).abs().max().item()
    assert err_x < 1e-12 and err_y < 1e-12, f"2D analytic inverse error too large: x={err_x}, y={err_y}"

    # 2. Strictly positive lower-triangular Jacobian determinant det(D Phi) = dphi_x/dx * dphi_y/dy > 0
    qx_g = qx.clone().requires_grad_(True)
    qy_g = qy.clone().requires_grad_(True)
    xi_g, eta_g = triangular_diffeo_2d_points(x_logits, y_table, qx_g, qy_g, inverse=False)
    dxi_dx, dxi_dy = torch.autograd.grad(xi_g.sum(), (qx_g, qy_g), retain_graph=True, allow_unused=True)
    deta_dy, = torch.autograd.grad(eta_g.sum(), (qy_g,))
    assert dxi_dy is None or dxi_dy.abs().max().item() == 0.0, "Non-triangular upper-right derivative!"
    det_jac = dxi_dx * deta_dy
    assert (dxi_dx > 0).all() and (deta_dy > 0).all() and (det_jac > 0).all(), f"Non-positive det(D Phi): {det_jac.min()}"

    # 3. Extreme logits across bf16/fp32/fp64 preserve strict monotonicity on 2D grids
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        xl = torch.full((2, 11), -1e4, device=dev, dtype=dt)
        xl[0, 0] = xl[1, -1] = 1e4
        yt = torch.full((2, 6, 11), -1e4, device=dev, dtype=dt)
        yt[0, :, 5] = yt[1, :, 0] = 1e4
        px, py = triangular_diffeo_2d_grid(xl, yt, 16, 16, inverse=False)
        assert px.dtype in (torch.float32, torch.float64) and py.dtype in (torch.float32, torch.float64)
        assert (px.diff(dim=-1) > 0).all() and (py.diff(dim=-2) > 0).all()
        assert px[:, :, 0].abs().max() < 1e-6 and (px[:, :, -1] - 1.0).abs().max() < 1e-6
        assert py[:, 0, :].abs().max() < 1e-6 and (py[:, -1, :] - 1.0).abs().max() < 1e-6
    print(f"[PASS] 2D Triangular Diffeomorphism: inv_err=({err_x:.2e}, {err_y:.2e}), min det(D Phi)={det_jac.min().item():.4e}")


def test_2d_exact_conservation_ood_fallback_and_epinet():
    """Verify exact fp64 2D conservation (<1e-14) at both 16->64 and 32->128,
    far-OOD fallback (<1e-12), and deterministic eval-mode Epinet variance.
    """
    torch.manual_seed(99)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for grid_sz, q_sz in ((16, 64), (32, 128)):
        for closed in (True, False):
            m = CoReNO2D(
                static_dim=6, support_dim=8, phys_ch=4, out_ch=1, d=16, grid_size=grid_sz,
                n_knots=8, n_cond_x=4, conserved_zero_moment=closed, cell_centered=True,
            ).double().to(dev)
            st_tr = torch.randn(128, 6, device=dev, dtype=torch.float64)
            sup_tr = torch.randn(128, 8, device=dev, dtype=torch.float64)
            m.fit_support_and_stats(st_tr, sup_tr)
            with torch.no_grad():
                for p in m.parameters():
                    if p.requires_grad and p.ndim >= 1:
                        p.add_(torch.randn_like(p) * 0.15)
            m.eval()

            B = 2
            u0 = torch.randn(B, 1, grid_sz, grid_sz, device=dev, dtype=torch.float64) + 1.0
            phys = torch.randn(B, 4, grid_sz, grid_sz, device=dev, dtype=torch.float64) + 1.0
            st = torch.randn(B, 6, device=dev, dtype=torch.float64)
            sup = torch.randn(B, 8, device=dev, dtype=torch.float64)

            out = m(u0, phys, st, sup, query_shape=(q_sz, q_sz))
            wc = quadrature_weights_2d(grid_sz, grid_sz, cell_centered=True, device=dev, dtype=torch.float64)
            wf = quadrature_weights_2d(q_sz, q_sz, cell_centered=True, device=dev, dtype=torch.float64)
            p_mean = (phys[:, :1] * wc).sum(dim=(-2, -1)).squeeze(-1)
            u_mean_c = (out["u_grid"] * wc).sum(dim=(-2, -1)).squeeze(-1)
            u_mean_f = (out["u_query"] * wf).sum(dim=(-2, -1)).squeeze(-1)
            expected = p_mean + out["lambda_sup"] * out["delta_flux"].squeeze(-1)
            if closed:
                assert out["delta_flux"].abs().max().item() == 0.0
            assert (u_mean_c - expected).abs().max().item() < 1e-14
            assert (u_mean_f - expected).abs().max().item() < 1e-14

            # Eval-mode Epinet variance is strictly positive and deterministic
            if grid_sz == 16:
                out2 = m(u0, phys, st, sup, query_shape=(q_sz, q_sz))
                torch.testing.assert_close(out["v_epist"], out2["v_epist"], rtol=0, atol=0)
                assert (out["v_epist"] > 0).all()

                # Far-OOD exact reduction -> u_grid == phys[:, :1] identically
                sup_far = torch.full((B, 8), 1e11, device=dev, dtype=torch.float64)
                out_far = m(u0, phys, st * 50.0, sup_far)
                assert out_far["lambda_sup"].max().item() < 1e-12
                assert (out_far["u_grid"] - phys[:, :1]).abs().max().item() < 1e-12

    # Calibration enforces gamma1 > 0 strictly
    def val_cb():
        a, b = m.risk_coefficients.tolist()
        return (a - 0.0625) ** 2 + (b - 0.01) ** 2
    rep = calibrate_risk(m, val_cb)
    assert rep["gamma_after"] == [0.0625, 0.01] and all(r["gamma1"] > 0 for r in rep["candidates"])
    print("[PASS] 2D fp64 Conservation (16->64 & 32->128), Far-OOD Fallback, Deterministic Epinet, Calibration")


def test_2d_model_factory_and_single_switch_parity():
    """Verify forward/backward for all 10 models in make_model_2d and exact single-switch parity."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kw = dict(static_dim=6, support_dim=8, phys_ch=4, out_ch=1, d=24, grid_size=16, n_knots=8, n_cond_x=4)
    u0 = torch.randn(3, 1, 16, 16, device=dev)
    phys = torch.randn(3, 4, 16, 16, device=dev)
    st = torch.randn(3, 6, device=dev)
    sup = torch.randn(3, 8, device=dev)
    y = torch.randn(3, 1, 16, 16, device=dev)

    names = (
        "CoReNO2D",
        "Abl2D_StaticDistGate",
        "Abl2D_FixedLambda1",
        "Abl2D_wo_Action",
        "Abl2D_wo_Warp",
        "Abl2D_wo_OrthoProj",
        "FNO2D_PriorResidual",
        "FNO2D_PriorResidual_FineGrid",
        "APHYNITY2D_FullPrior",
        "DeepONet2D_PriorResidual",
    )
    for name in names:
        m = make_model_2d(name, **kw).to(dev)
        m.fit_support_and_stats(torch.randn(32, 6, device=dev), torch.randn(32, 8, device=dev))
        out = m(u0, phys, st, sup, query_shape=(32, 32))
        assert out["u_grid"].shape == (3, 1, 16, 16) and out["u_query"].shape == (3, 1, 32, 32)
        loss = compute_coreno_2d_loss(out, y)
        loss.backward()
        assert torch.isfinite(loss).item()

    # Same-seed state_dict parity across ALL FIVE 2D factory ablations
    torch.manual_seed(17)
    base = make_model_2d("CoReNO2D", **kw).to(dev).eval()
    for sw in ("Abl2D_StaticDistGate", "Abl2D_FixedLambda1", "Abl2D_wo_Action", "Abl2D_wo_Warp", "Abl2D_wo_OrthoProj"):
        torch.manual_seed(17)
        alt = make_model_2d(sw, **kw).to(dev).eval()
        assert base.state_dict().keys() == alt.state_dict().keys()
        assert all(torch.equal(a, b) for a, b in zip(base.state_dict().values(), alt.state_dict().values()))
    print("[PASS] All 10 2D models forward/backward + all-5 factory switch state-dict parity OK")
