"""End-to-End Model Invariant Tests for CoRe-NO v6.0 (SH-FNO, SH-Transolver, 1D & 2D, FluxFNO)."""
import torch
from core_no.train_v6 import make_model_v6, make_model_2d_v6, compute_shno_loss_1d, compute_shno_loss_2d, calibrate_hdiv_1d, calibrate_hdiv_2d


def test_1d_sh_fno_and_transolver_invariants_and_far_ood_explosion_proof():
    torch.manual_seed(10)
    B, T, fc, sd, sup, N = 4, 16, 3, 12, 8, 32
    f_seq = torch.randn(B, T, fc, dtype=torch.float64)
    s_inv = torch.randn(B, sd, dtype=torch.float64)
    sup_tr = torch.randn(64, sup, dtype=torch.float64)
    pg_tr = torch.randn(64, N, 4, dtype=torch.float64)
    pg = torch.randn(B, N, 4, dtype=torch.float64)
    ph = torch.randn(B, 6, dtype=torch.float64)
    y = pg[..., 0] + 0.3 * torch.randn(B, N, dtype=torch.float64)

    for name in ("SH_FNO", "SH_Transolver", "FNO_ProbConserv", "Abl_PriorProbConserv", "Abl_PureHMinus1", "FluxFNO_PriorResidual"):
        for periodic in (False, True):
            m = make_model_v6(
                name, forcing_ch=fc, static_dim=sd, support_dim=sup, d=32, nz=N,
                phys_ch=4, hyst_dim=6, u_scale=2.0, u_shift=0.0,
                conserved_zero_moment=True, periodic_domain=periodic, dilations=(1, 2, 4),
            ).double()
            m.fit_support_and_stats(torch.randn(64, sd, dtype=torch.float64), sup_tr, phys_train=pg_tr)
            # Check masked interior hole conservation on nonperiodic!
            w_hole = None
            if not periodic and name != "FluxFNO_PriorResidual":
                w_hole = torch.rand(B, N, dtype=torch.float64) + 0.1
                w_hole[:, 10:14] = 0.0
                w_hole = w_hole / w_hole.sum(dim=-1, keepdim=True)
            out = m(f_seq, s_inv, support_vec=sup_tr[:B], phys_grid=pg, phys_hyst=ph,
                    quad_weights=w_hole, return_post_diag=True)
            # Check exact conservation
            w_check = w_hole if w_hole is not None else (
                torch.full((B, N), 1.0 / N, dtype=torch.float64) if periodic
                else torch.cat([torch.full((B, 1), 0.5 / (N - 1), dtype=torch.float64),
                                torch.full((B, N - 2), 1.0 / (N - 1), dtype=torch.float64),
                                torch.full((B, 1), 0.5 / (N - 1), dtype=torch.float64)], dim=-1)
            )
            cons_err = (w_check * (out["u_grid"] - pg[..., 0])).sum(dim=-1).abs().max().item()
            assert cons_err < 1e-13, f"{name} periodic={periodic} cons_err={cons_err}"

            # Check backward gradient flow through implicit adjoint
            if name != "FluxFNO_PriorResidual":
                loss = compute_shno_loss_1d(out, y, w=w_check)
            else:
                loss = (out["u_grid"] - y).square().mean()
            loss.backward()
            grad_norm = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
            assert grad_norm > 0.0

    # Check UNCONDITIONAL far-OOD fallback even under HUGE unbounded residual & UNBOUNDED prior!
    m = make_model_v6("SH_FNO", forcing_ch=fc, static_dim=sd, support_dim=sup, d=32, nz=N,
                      phys_ch=4, hyst_dim=6, u_scale=2.0, conserved_zero_moment=True, periodic_domain=False, dilations=(1, 2, 4)).double()
    m.fit_support_and_stats(torch.randn(64, sd, dtype=torch.float64), sup_tr, phys_train=pg_tr)
    m.eval()
    pg_huge = pg.clone()
    pg_huge[..., 0] = 1e6 + 100.0 * pg[..., 0]  # unbounded huge prior!
    sup_far = torch.full((B, sup), 1e6, dtype=torch.float64)
    q_fine = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(0).expand(B, -1)
    out_far = m(f_seq, s_inv, support_vec=sup_far, phys_grid=pg_huge, phys_hyst=ph, s_query=q_fine)
    assert (out_far["u_grid"] - pg_huge[..., 0]).abs().max().item() < 1e-10
    # Fine super-resolution conservation on 128 grid!
    out_sr = m(f_seq, s_inv, support_vec=sup_tr[:B], phys_grid=pg, phys_hyst=ph, s_query=q_fine)
    wf = torch.cat([torch.full((B, 1), 0.5 / 127, dtype=torch.float64),
                    torch.full((B, 126), 1.0 / 127, dtype=torch.float64),
                    torch.full((B, 1), 0.5 / 127, dtype=torch.float64)], dim=-1)
    from core_no.models import interp_1d_uniform
    p_fine = interp_1d_uniform(pg[..., 0], q_fine)
    assert (wf * (out_sr["u_query"] - p_fine)).sum(dim=-1).abs().max().item() < 1e-13

    # Calibration test
    val_b = [dict(forcing_seq=f_seq, static_inv=s_inv, support_vec=sup_tr[:B], phys_grid=pg, phys_hyst=ph, y=y)]
    cal = calibrate_hdiv_1d(m, val_b)
    assert cal["tau_ood"] >= 1e-4


def test_2d_sh_fno_and_transolver_periodic_and_neumann_invariants():
    torch.manual_seed(20)
    B, C, H, W, sd, sup = 2, 2, 8, 8, 6, 6
    u0 = torch.randn(B, C, H, W, dtype=torch.float64)
    pg = torch.randn(B, C + 2, H, W, dtype=torch.float64)
    s_inv = torch.randn(B, sd, dtype=torch.float64)
    sup_tr = torch.randn(32, sup, dtype=torch.float64)
    y = pg[:, :C] + 0.2 * torch.randn(B, C, H, W, dtype=torch.float64)

    for name in ("SH_FNO2D", "SH_Transolver2D", "FNO2D_ProbConserv", "Abl_PriorProbConserv2D", "FluxFNO2D_PriorResidual"):
        for periodic in (False, True):
            m = make_model_2d_v6(
                name, static_dim=sd, support_dim=sup, phys_ch=C + 2, out_ch=C, d=24, grid_size=H,
                u_scale=1.0, u_shift=0.0, conserved_zero_moment=True, periodic_domain=periodic,
            ).double()
            m.fit_support_and_stats(torch.randn(32, sd, dtype=torch.float64), sup_tr)
            out = m(u0, pg, s_inv, support_vec=sup_tr[:B], query_shape=(16, 16), return_post_diag=False)
            c_err = (out["u_grid"] - pg[:, :C]).mean(dim=(-2, -1)).abs().max().item()
            f_err = (out["u_query"] - pg[:, :C].mean(dim=(-2, -1), keepdim=True)).mean(dim=(-2, -1)).abs().max().item()
            assert c_err < 1e-12, f"{name} periodic={periodic} coarse cons err={c_err}"
            assert f_err < 1e-12, f"{name} periodic={periodic} fine cons err={f_err}"
            loss = compute_shno_loss_2d(out, y) if name != "FluxFNO2D_PriorResidual" else (out["u_grid"] - y).square().mean()
            loss.backward()
            assert sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None) > 0.0

    # Far-OOD fallback on periodic 2D!
    m2 = make_model_2d_v6("SH_FNO2D", static_dim=sd, support_dim=sup, phys_ch=C + 2, out_ch=C, d=24, grid_size=H,
                          u_scale=1.0, conserved_zero_moment=True, periodic_domain=True).double()
    m2.fit_support_and_stats(torch.randn(32, sd, dtype=torch.float64), sup_tr)
    m2.eval()
    out_f = m2(u0, pg, s_inv, support_vec=torch.full((B, sup), 1e6, dtype=torch.float64))
    assert (out_f["u_grid"] - pg[:, :C]).abs().max().item() < 1e-10

    val_b = [dict(u0=u0, phys_grid=pg, static_inv=s_inv, support_vec=sup_tr[:B], y=y)]
    cal2 = calibrate_hdiv_2d(m2, val_b)
    assert cal2["tau_ood"] >= 1e-4
