"""End-to-End Model Invariant Tests for CoRe-NO v6.1 (SH-FNO, SH-Transolver, Single-Switch Ablations, FluxFNO+Zalesak)."""
import torch
from core_no.models import interp_1d_uniform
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

    for name in ("SH_FNO", "SH_Transolver", "FNO_ProbConserv", "Abl_PriorProbConserv",
                 "Abl_PureHMinus1", "Abl_HomogeneousMob", "Abl_EpistemicOnly",
                 "FluxFNO_PriorResidual", "FluxFNO_Zalesak"):
        for periodic in (False, True):
            bounds = (-5.0, 5.0) if name == "FluxFNO_Zalesak" else None
            pg_use = pg.clamp(-4.0, 4.0) if bounds is not None else pg
            m = make_model_v6(
                name, forcing_ch=fc, static_dim=sd, support_dim=sup, d=32, nz=N,
                phys_ch=4, hyst_dim=6, u_scale=2.0, u_shift=0.0,
                conserved_zero_moment=True, periodic_domain=periodic,
                periodic_endpoint_dup=False, dilations=(1, 2, 4), admissible_bounds=bounds,
            ).double()
            m.fit_support_and_stats(torch.randn(64, sd, dtype=torch.float64), sup_tr, phys_train=pg_tr)
            w_hole = None
            if not periodic and not name.startswith("FluxFNO"):
                w_hole = torch.rand(B, N, dtype=torch.float64) + 0.1
                w_hole[:, 10:14] = 0.0
                w_hole = w_hole / w_hole.sum(dim=-1, keepdim=True)
            out = m(f_seq, s_inv, support_vec=sup_tr[:B], phys_grid=pg_use, phys_hyst=ph,
                    quad_weights=w_hole, return_post_diag=True)
            w_check = w_hole if w_hole is not None else (
                torch.full((B, N), 1.0 / N, dtype=torch.float64) if periodic
                else torch.cat([torch.full((B, 1), 0.5 / (N - 1), dtype=torch.float64),
                                torch.full((B, N - 2), 1.0 / (N - 1), dtype=torch.float64),
                                torch.full((B, 1), 0.5 / (N - 1), dtype=torch.float64)], dim=-1)
            )
            cons_err = (w_check * (out["u_grid"] - pg_use[..., 0])).sum(dim=-1).abs().max().item()
            assert cons_err < 1e-13, f"{name} periodic={periodic} cons_err={cons_err}"
            if bounds is not None:
                assert out["u_grid"].min().item() >= bounds[0] - 1e-12
                assert out["u_grid"].max().item() <= bounds[1] + 1e-12

            loss = compute_shno_loss_1d(out, y, w=w_check) if not name.startswith("FluxFNO") else (out["u_grid"] - y).square().mean()
            loss.backward()
            grad_norm = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
            assert grad_norm > 0.0

    # Check UNCONDITIONAL far-OOD fallback WITH NONZERO flux_head + frozen randomized prior heads!
    m = make_model_v6("SH_FNO", forcing_ch=fc, static_dim=sd, support_dim=sup, d=32, nz=N,
                      phys_ch=4, hyst_dim=6, u_scale=2.0, conserved_zero_moment=True,
                      periodic_domain=False, dilations=(1, 2, 4)).double()
    assert all(not p.requires_grad for ph_m in m.prior_heads for p in ph_m.parameters())
    with torch.no_grad():
        torch.nn.init.normal_(m.flux_head.weight, mean=0.0, std=0.5)
        torch.nn.init.normal_(m.flux_head.bias, mean=0.0, std=0.2)
    m.fit_support_and_stats(torch.randn(64, sd, dtype=torch.float64), sup_tr, phys_train=pg_tr)
    m.eval()
    pg_huge = pg.clone()
    pg_huge[..., 0] = 1e6 + 100.0 * pg[..., 0]
    sup_far = torch.full((B, sup), 1e6, dtype=torch.float64)
    q_fine = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(0).expand(B, -1)
    out_far = m(f_seq, s_inv, support_vec=sup_far, phys_grid=pg_huge, phys_hyst=ph, s_query=q_fine)
    # 1 ULP of 1e6 in float64 is 1.16e-10, so check both < 1e-9 absolute and < 1e-15 relative!
    assert (out_far["u_grid"] - pg_huge[..., 0]).abs().max().item() < 1e-9
    assert ((out_far["u_grid"] - pg_huge[..., 0]).abs() / pg_huge[..., 0].abs().clamp_min(1.0)).max().item() < 1e-15
    out_sr = m(f_seq, s_inv, support_vec=sup_tr[:B], phys_grid=pg, phys_hyst=ph, s_query=q_fine)
    wf = torch.cat([torch.full((B, 1), 0.5 / 127, dtype=torch.float64),
                    torch.full((B, 126), 1.0 / 127, dtype=torch.float64),
                    torch.full((B, 1), 0.5 / 127, dtype=torch.float64)], dim=-1)
    p_fine = interp_1d_uniform(pg[..., 0], q_fine)
    assert (wf * (out_sr["u_query"] - p_fine)).sum(dim=-1).abs().max().item() < 1e-13

    # Calibration test + A5 epistemic_only literal tau_ood == 0.0 test!
    val_b = [dict(forcing_seq=f_seq, static_inv=s_inv, support_vec=sup_tr[:B], phys_grid=pg, phys_hyst=ph, y=y)]
    cal = calibrate_hdiv_1d(m, val_b)
    assert cal["tau_ood"] >= 1e-4

    m_ep = make_model_v6("Abl_EpistemicOnly", forcing_ch=fc, static_dim=sd, support_dim=sup, d=32, nz=N,
                         phys_ch=4, hyst_dim=6, u_scale=2.0, conserved_zero_moment=True,
                         periodic_domain=False, dilations=(1, 2, 4)).double()
    m_ep.fit_support_and_stats(torch.randn(64, sd, dtype=torch.float64), sup_tr, phys_train=pg_tr)
    cal_ep = calibrate_hdiv_1d(m_ep, val_b)
    assert cal_ep["tau_ood"] == 0.0 and float(m_ep.tau_ood.item()) == 0.0


def test_a6_flux_fno_periodic_constant_flux_zero_divergence():
    """Verify FluxFNO1DBaseline & SH_FNO on BOTH periodic_endpoint_dup=True coarse64 AND fine1024 periodic ring!"""
    torch.manual_seed(16)
    B, T, fc, sd, sup = 2, 8, 3, 6, 4
    f_seq = torch.randn(B, T, fc, dtype=torch.float64)
    s_inv = torch.randn(B, sd, dtype=torch.float64)
    sup_tr = torch.randn(32, sup, dtype=torch.float64)
    # Periodic coarse64 prior with duplicate endpoint p[:, 63] == p[:, 0]
    x63 = torch.arange(63, dtype=torch.float64) / 63.0
    p63 = torch.sin(2.0 * 3.141592653589793 * x63).unsqueeze(0).expand(B, -1) + 1.5
    p64 = torch.cat([p63, p63[:, :1]], dim=-1)
    pg64 = p64.unsqueeze(-1).expand(B, 64, 4).clone()
    q1024 = (torch.arange(1024, dtype=torch.float64) / 1024.0).unsqueeze(0).expand(B, -1)
    p1024 = interp_1d_uniform(p64, q1024)
    w_trap = torch.cat([torch.full((1, 1), 0.5 / 63.0, dtype=torch.float64),
                        torch.full((1, 62), 1.0 / 63.0, dtype=torch.float64),
                        torch.full((1, 1), 0.5 / 63.0, dtype=torch.float64)], dim=-1)

    for mname in ("SH_FNO", "FluxFNO_PriorResidual", "FluxFNO_Zalesak"):
        bounds = (0.0, 5.0) if mname == "FluxFNO_Zalesak" else None
        m = make_model_v6(mname, forcing_ch=fc, static_dim=sd, support_dim=sup, d=16, nz=64,
                          phys_ch=4, hyst_dim=0, u_scale=1.0, conserved_zero_moment=True,
                          periodic_domain=True, periodic_endpoint_dup=True, dilations=(1, 2),
                          admissible_bounds=bounds).double()
        m.fit_support_and_stats(torch.randn(32, sd, dtype=torch.float64), sup_tr, phys_train=pg64.repeat(16, 1, 1))
        if hasattr(m, "flux_proj"):
            with torch.no_grad():
                m.flux_proj.bias.fill_(2.5)  # constant nonzero flux!
        # Test BOTH quad_weights=None AND explicit trapezoidal quad_weights (fixes Codex v6.1 A6!)
        for qw in (None, w_trap.expand(B, -1)):
            out = m(f_seq, s_inv, support_vec=sup_tr[:B], phys_grid=pg64, s_query=q1024, quad_weights=qw)
            # 1. Exact coarse64 trapezoidal conservation AND exact periodicity u[:, 0] == u[:, 63]
            assert (w_trap * (out["u_grid"] - p64)).sum(dim=-1).abs().max().item() < 1e-13
            assert (out["u_grid"][:, 0] - out["u_grid"][:, -1]).abs().max().item() < 1e-13
            # 2. Exact fine1024 periodic ring conservation (< 1e-13 — kills v6.0 1e-4 bug!)
            assert (out["u_query"] - p1024).mean(dim=-1).abs().max().item() < 1e-13
            # 3. Constant flux on FluxFNO produces ZERO boundary spikes on coarse64 & fine1024!
            if mname == "FluxFNO_PriorResidual":
                assert (out["u_grid"] - p64).abs().max().item() < 1e-13
                assert (out["u_query"] - p1024).abs().max().item() < 1e-13


def test_2d_sh_fno_and_transolver_periodic_and_neumann_invariants():
    torch.manual_seed(20)
    B, C, H, W, sd, sup = 2, 2, 8, 8, 6, 6
    u0 = torch.randn(B, C, H, W, dtype=torch.float64)
    pg = torch.randn(B, C + 2, H, W, dtype=torch.float64)
    s_inv = torch.randn(B, sd, dtype=torch.float64)
    sup_tr = torch.randn(32, sup, dtype=torch.float64)
    y = pg[:, :C] + 0.2 * torch.randn(B, C, H, W, dtype=torch.float64)

    for name in ("SH_FNO2D", "SH_Transolver2D", "FNO2D_ProbConserv", "Abl_PriorProbConserv2D",
                 "Abl_PureHMinus1_2D", "Abl_HomogeneousMob2D", "Abl_EpistemicOnly2D",
                 "FluxFNO2D_PriorResidual", "FluxFNO2D_Zalesak"):
        for periodic in (False, True):
            bounds = (-5.0, 5.0) if name == "FluxFNO2D_Zalesak" else None
            pg_use = pg.clamp(-4.0, 4.0) if bounds is not None else pg
            m = make_model_2d_v6(
                name, static_dim=sd, support_dim=sup, phys_ch=C + 2, out_ch=C, d=24, grid_size=H,
                u_scale=1.0, u_shift=0.0, conserved_zero_moment=True, periodic_domain=periodic,
                admissible_bounds=bounds,
            ).double()
            m.fit_support_and_stats(torch.randn(32, sd, dtype=torch.float64), sup_tr)
            out = m(u0, pg_use, s_inv, support_vec=sup_tr[:B], query_shape=(16, 16), return_post_diag=False)
            c_err = (out["u_grid"] - pg_use[:, :C]).mean(dim=(-2, -1)).abs().max().item()
            f_err = (out["u_query"] - pg_use[:, :C].mean(dim=(-2, -1), keepdim=True)).mean(dim=(-2, -1)).abs().max().item()
            assert c_err < 1e-12, f"{name} periodic={periodic} coarse cons err={c_err}"
            assert f_err < 1e-12, f"{name} periodic={periodic} fine cons err={f_err}"
            if bounds is not None:
                assert out["u_grid"].min().item() >= bounds[0] - 1e-12
                assert out["u_grid"].max().item() <= bounds[1] + 1e-12
            loss = compute_shno_loss_2d(out, y) if not name.startswith("FluxFNO2D") else (out["u_grid"] - y).square().mean()
            loss.backward()
            assert sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None) > 0.0

    # Far-OOD fallback on periodic 2D WITH NONZERO flux heads + literal tau_ood=0 in Abl_EpistemicOnly2D!
    m2 = make_model_2d_v6("SH_FNO2D", static_dim=sd, support_dim=sup, phys_ch=C + 2, out_ch=C, d=24, grid_size=H,
                          u_scale=1.0, conserved_zero_moment=True, periodic_domain=True).double()
    with torch.no_grad():
        torch.nn.init.normal_(m2.flux_x.weight, mean=0.0, std=0.5)
        torch.nn.init.normal_(m2.flux_y.weight, mean=0.0, std=0.5)
    m2.fit_support_and_stats(torch.randn(32, sd, dtype=torch.float64), sup_tr)
    m2.eval()
    out_f = m2(u0, pg, s_inv, support_vec=torch.full((B, sup), 1e6, dtype=torch.float64))
    assert (out_f["u_grid"] - pg[:, :C]).abs().max().item() < 1e-10

    val_b = [dict(u0=u0, phys_grid=pg, static_inv=s_inv, support_vec=sup_tr[:B], y=y)]
    cal2 = calibrate_hdiv_2d(m2, val_b)
    assert cal2["tau_ood"] >= 1e-4

    m2_ep = make_model_2d_v6("Abl_EpistemicOnly2D", static_dim=sd, support_dim=sup, phys_ch=C + 2, out_ch=C, d=24, grid_size=H,
                             u_scale=1.0, conserved_zero_moment=True, periodic_domain=True).double()
    m2_ep.fit_support_and_stats(torch.randn(32, sd, dtype=torch.float64), sup_tr)
    cal2_ep = calibrate_hdiv_2d(m2_ep, val_b)
    assert cal2_ep["tau_ood"] == 0.0 and float(m2_ep.tau_ood.item()) == 0.0


def test_reproduce_all_cli_parsers():
    """Verify every PDE reproduction route built by reproduce_all.py parses cleanly against real argparse parsers!"""
    import ast
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    src = (root / "reproduce_all.py").read_text(encoding="utf-8")
    assert "--out_json" not in src.split("if args.pdebench:")[1], "PDEBench routes must pass --out, not --out_json!"
    assert '"burgers,advection,1d_cfd,diffsorp"' not in src, "1D --tasks must be space-separated tokens!"

    # Replay all 4 PDE commands through the real runners' argparse via --help / dry parse check
    for script, argv in [
        ("pdebench_official/run_pdebench_1d_v60.py",
         ["--tasks", "burgers", "advection", "1d_cfd", "diffsorp", "--data_dir", "/tmp/d", "--n_steps", "1600", "--batch_size", "256", "--out", "/tmp/o.json"]),
        ("pdebench_official/run_pdebench_2d_v60.py",
         ["--task", "2D_ConsVortex", "--n_steps", "1200", "--batch_size", "64", "--out", "/tmp/o.json"]),
        ("pdebench_official/run_pdebench_2d_v60.py",
         ["--task", "2D_rdb", "--h5_path", "/tmp/r.h5", "--n_steps", "1200", "--batch_size", "64", "--out", "/tmp/o.json"]),
        ("pdebench_official/run_pdebench_2d_v60.py",
         ["--task", "2D_diffreact", "--h5_path", "/tmp/dr.h5", "--n_steps", "1200", "--batch_size", "64", "--out", "/tmp/o.json"]),
    ]:
        code = (
            "import sys, argparse, runpy\n"
            "orig = argparse.ArgumentParser.parse_args\n"
            "def _p(self, args=None, namespace=None):\n"
            f"    ns = orig(self, {argv!r}, namespace)\n"
            "    print('PARSED_OK')\n"
            "    sys.exit(0)\n"
            "argparse.ArgumentParser.parse_args = _p\n"
            f"runpy.run_path({str(root / script)!r}, run_name='__main__')\n"
        )
        r = subprocess.run([sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True)
        assert r.returncode == 0 and "PARSED_OK" in r.stdout, f"{script} failed: {r.stderr}"
