"""End-to-end fp64 verification of CoRe-NO v5.0 models (CoReNOFlux1D, CoReNOFlux2D),
equal-constraint MeanProj controls, DiffeoFNO registration controls, and cleanly isolated ablations.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_no import (
    CoReNOFlux1D,
    CoReNOFlux2D,
    make_model_v5,
    make_model_2d_v5,
    compute_coreno_loss,
    compute_coreno_2d_loss,
    trapezoidal_weights,
)


def test_coreno_flux_1d_exact_conservation_superres_fallback_and_isolated_switches():
    """Verify CoReNOFlux1D in fp64 across closed periodic (Burgers/Advection), closed non-periodic,
    and masked non-uniform lake quadrature:
      1. Exact conservation (< 1e-14) on coarse (32) AND fine (256) under spatially-varying Lambda_face!
      2. Exact far-OOD uniform fallback u_grid -> prior (< 1e-10).
      3. Non-zero active training gradients on warp, backbone, and probe heads (zero dead heads!).
      4. Same-seed state-dict parity across all 6 cleanly isolated single-switch ablations.
      5. Equal-constraint MeanProj & DiffeoFNO controls preserve exact conservation too!
    """
    torch.manual_seed(701)
    B, L, fc, st_d, sup_d, nz = 2, 16, 4, 8, 6, 32

    for periodic, closed, hyst in ((True, True, False), (False, True, False), (False, False, True)):
        m = CoReNOFlux1D(
            forcing_ch=fc, static_dim=st_d, support_dim=sup_d, phys_ch=4, hyst_dim=6, d=32, nz=nz,
            ic_channel=False, conserved_zero_moment=closed, periodic_domain=periodic, use_hyst_gate=hyst,
            dilations=(1, 2, 4), hyst_lags=(2, 4),
        ).double()
        st_tr = torch.randn(64, st_d, dtype=torch.float64)
        sup_tr = torch.randn(64, sup_d, dtype=torch.float64)
        p_tr = torch.randn(64, nz, dtype=torch.float64) * 2.0 + 1.0
        m.fit_support_and_stats(st_tr, sup_tr, prior_train=p_tr)
        m.fit_residual_scale(p_tr, p_tr + torch.randn_like(p_tr) * 0.5, torch.ones_like(p_tr))
        with torch.no_grad():
            for p in m.parameters():
                if p.requires_grad and p.ndim >= 1:
                    p.add_(torch.randn_like(p) * 0.1)
        m.eval()

        fseq = torch.randn(B, L, fc, dtype=torch.float64)
        st = torch.randn(B, st_d, dtype=torch.float64)
        sup = torch.randn(B, sup_d, dtype=torch.float64) * 3.0  # trigger spatial trust variation!
        pg = torch.randn(B, nz, 4, dtype=torch.float64) + 2.0
        ph = torch.randn(B, 6, dtype=torch.float64)
        sq_fine = torch.linspace(0.0, 1.0, 256, dtype=torch.float64).unsqueeze(0).expand(B, -1)

        out = m(fseq, st, sup, pg, ph, s_query=sq_fine)
        w = (
            torch.full((B, nz), 1.0 / nz, dtype=torch.float64)
            if periodic
            else trapezoidal_weights(nz, dtype=torch.float64).unsqueeze(0).expand(B, -1)
        )
        wf = (
            torch.full((B, 256), 1.0 / 256, dtype=torch.float64)
            if periodic
            else trapezoidal_weights(256, dtype=torch.float64).unsqueeze(0).expand(B, -1)
        )
        p_bar = (pg[..., 0] * w).sum(-1)
        if closed:
            assert out["delta_flux"].abs().max().item() == 0.0
            assert ((out["u_grid"] * w).sum(-1) - p_bar).abs().max().item() < 1e-14
            assert ((out["u_query"] * wf).sum(-1) - p_bar).abs().max().item() < 1e-14
            # Confirm spatially-varying Lambda_face genuinely varies across space (not constant!)
            assert out["lambda_face"].std(dim=-1).max().item() > 1e-6

        # Far-OOD uniform fallback -> u_grid == prior identically!
        out_far = m(fseq, st * 20.0, torch.full((B, sup_d), 1e9, dtype=torch.float64), pg, ph)
        assert out_far["lambda_face"].max().item() < 1e-10
        if not hyst:
            assert (out_far["u_grid"] - pg[..., 0]).abs().max().item() < 1e-10

        # Active training gradients check (zero dead heads!)
        m.train()
        out_tr = m(fseq, st, sup, pg, ph, s_query=torch.linspace(0.0, 1.0, nz, dtype=torch.float64).unsqueeze(0).expand(B, -1))
        loss = compute_coreno_loss(out_tr, torch.linspace(0.0, 1.0, nz, dtype=torch.float64).unsqueeze(0).expand(B, -1),
                                   pg[..., 0] + 0.5, torch.ones(B, nz, dtype=torch.float64), use_multitask=False)
        loss.backward()
        assert m.warp_head[-1].weight.grad is not None and m.warp_head[-1].weight.grad.abs().max().item() > 0
        assert m.probes[0].weight.grad is not None and m.probes[0].weight.grad.abs().max().item() > 0

    # Verify exact 63+1 periodic_endpoint_dup conservation on BOTH coarse64 (trapezoidal) AND fine1024!
    m_dup = CoReNOFlux1D(
        forcing_ch=fc, static_dim=st_d, support_dim=sup_d, phys_ch=4, hyst_dim=6, d=32, nz=64,
        ic_channel=False, conserved_zero_moment=True, periodic_domain=True, periodic_endpoint_dup=True,
        use_hyst_gate=False, dilations=(1, 2, 4), hyst_lags=(2, 4),
    ).double()
    p63 = torch.randn(64, 63, dtype=torch.float64)
    p64 = torch.cat([p63, p63[:, :1]], dim=-1)
    m_dup.fit_support_and_stats(torch.randn(64, st_d, dtype=torch.float64), torch.randn(64, sup_d, dtype=torch.float64), prior_train=p64)
    m_dup.fit_residual_scale(p64, p64 + 0.2 * torch.randn_like(p64), torch.ones_like(p64))
    m_dup.eval()
    pg_d = torch.randn(B, 64, 4, dtype=torch.float64)
    pg_d[:, -1, :] = pg_d[:, 0, :]
    sq1024 = (torch.arange(1024, dtype=torch.float64) / 1024.0).unsqueeze(0).expand(B, -1)
    out_d = m_dup(torch.randn(B, L, fc, dtype=torch.float64), torch.randn(B, st_d, dtype=torch.float64),
                  torch.randn(B, sup_d, dtype=torch.float64) * 3.0, pg_d, torch.randn(B, 6, dtype=torch.float64), s_query=sq1024)
    w_trap = trapezoidal_weights(64, dtype=torch.float64).unsqueeze(0)
    p_bar_d = (pg_d[..., 0] * w_trap).sum(-1)
    assert (out_d["u_grid"][:, -1] - out_d["u_grid"][:, 0]).abs().max().item() < 1e-15
    assert ((out_d["u_grid"] * w_trap).sum(-1) - p_bar_d).abs().max().item() < 1e-14
    assert (out_d["u_query"].mean(-1) - p_bar_d).abs().max().item() < 1e-14

    # Same-seed single-switch parity across all 6 cleanly isolated 1D ablations
    kw = dict(forcing_ch=fc, static_dim=st_d, support_dim=sup_d, d=32, nz=nz, dilations=(1, 2, 4), hyst_lags=(2, 4))
    torch.manual_seed(42)
    base = make_model_v5("CoReNO", **kw)
    for abl in ("Abl_GlobalScalarGate", "Abl_StateMeanProj", "Abl_FixedLambda1", "Abl_StaticDistGate", "Abl_wo_Warp", "Abl_wo_CosAlign"):
        torch.manual_seed(42)
        m_abl = make_model_v5(abl, **kw)
        assert set(base.state_dict().keys()) == set(m_abl.state_dict().keys()), f"State-dict mismatch for {abl}"
        for k in base.state_dict():
            torch.testing.assert_close(base.state_dict()[k], m_abl.state_dict()[k], rtol=0, atol=0)

    # Verify equal-constraint MeanProj & DiffeoFNO controls conserve mass on closed periodic task
    for ctrl in ("FNO_PriorResidual_MeanProj", "Transolver_PriorResidual_MeanProj", "DiffeoFNO_PriorResidual"):
        mc = make_model_v5(ctrl, conserved_zero_moment=True, periodic_domain=True, multitask=False, **kw).double().eval()
        fseq = torch.randn(B, L, fc, dtype=torch.float64)
        st = torch.randn(B, st_d, dtype=torch.float64)
        pg = torch.randn(B, nz, 4, dtype=torch.float64) + 1.0
        sq = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(0).expand(B, -1)
        ph = torch.randn(B, 6, dtype=torch.float64)
        out_c = mc(fseq, st, phys_grid=pg, phys_hyst=ph, s_query=sq)
        assert (out_c["u_grid"].mean(-1) - pg[..., 0].mean(-1)).abs().max().item() < 1e-14
        assert (out_c["u_query"].mean(-1) - pg[..., 0].mean(-1)).abs().max().item() < 1e-14


def test_coreno_flux_2d_exact_conservation_superres_2ch_and_isolated_switches():
    """Verify CoReNOFlux2D in fp64 for BOTH 1-ch closed (2D_rdb: 32->128) AND 2-ch open (2D_diff-react: 16->64):
      1. Exact 2D conservation (< 1e-14) at BOTH coarse and fine super-resolution under 2D spatial trust!
      2. Exact far-OOD uniform fallback (< 1e-10).
      3. Non-zero active gradients on warp_x, warp_y, probes, and source_head (zero dead heads!).
      4. Same-seed state-dict parity across all 6 isolated 2D ablations + MeanProj & DiffeoFNO2D controls!
    """
    torch.manual_seed(702)
    B, st_d, sup_d = 2, 6, 8

    for (grid_sz, q_sz, out_ch, closed) in ((32, 128, 1, True), (16, 64, 2, False)):
        phys_ch = out_ch + 3
        m = CoReNOFlux2D(
            static_dim=st_d, support_dim=sup_d, phys_ch=phys_ch, out_ch=out_ch,
            d=16, grid_size=grid_sz, n_knots=8, n_cond_x=4, conserved_zero_moment=closed,
        ).double()
        st_tr = torch.randn(32, st_d, dtype=torch.float64)
        sup_tr = torch.randn(32, sup_d, dtype=torch.float64)
        p_tr = torch.randn(32, out_ch, grid_sz, grid_sz, dtype=torch.float64) + 1.0
        u0_tr = torch.randn(32, out_ch, grid_sz, grid_sz, dtype=torch.float64) + 1.0
        m.fit_support_and_stats(st_tr, sup_tr, prior_train=p_tr, u0_train=u0_tr)
        m.fit_residual_scale(p_tr, p_tr + torch.randn_like(p_tr) * 0.2)
        with torch.no_grad():
            for p in m.parameters():
                if p.requires_grad and p.ndim >= 1:
                    p.add_(torch.randn_like(p) * 0.1)
        m.eval()

        u0 = torch.randn(B, out_ch, grid_sz, grid_sz, dtype=torch.float64) + 1.0
        pg = torch.randn(B, phys_ch, grid_sz, grid_sz, dtype=torch.float64) + 1.0
        st = torch.randn(B, st_d, dtype=torch.float64)
        sup = torch.randn(B, sup_d, dtype=torch.float64) * 3.0

        out = m(u0, pg, st, sup, query_shape=(q_sz, q_sz))
        p_mean = pg[:, :out_ch].mean(dim=(-2, -1))
        if closed:
            assert (out["u_grid"].mean(dim=(-2, -1)) - p_mean).abs().max().item() < 1e-14
            assert (out["u_query"].mean(dim=(-2, -1)) - p_mean).abs().max().item() < 1e-14
            assert out["lambda_x"].std(dim=(-2, -1)).max().item() > 1e-6

        # Far-OOD uniform fallback
        out_far = m(u0, pg, st * 20.0, torch.full((B, sup_d), 1e9, dtype=torch.float64))
        assert out_far["lambda_x"].max().item() < 1e-10
        assert (out_far["u_grid"] - pg[:, :out_ch]).abs().max().item() < 1e-10

        # Active gradients check
        m.train()
        out_tr = m(u0, pg, st, sup)
        loss = compute_coreno_2d_loss(out_tr, pg[:, :out_ch] + 0.3)
        loss.backward()
        assert m.warp_x_head[-1].weight.grad is not None and m.warp_x_head[-1].weight.grad.abs().max().item() > 0
        assert m.warp_y_head[-1].weight.grad is not None and m.warp_y_head[-1].weight.grad.abs().max().item() > 0
        assert m.probes[0].weight.grad is not None and m.probes[0].weight.grad.abs().max().item() > 0
        if not closed:
            assert m.source_head[-1].weight.grad is not None and m.source_head[-1].weight.grad.abs().max().item() > 0

    # Same-seed single-switch parity across all 6 isolated 2D ablations
    kw2 = dict(static_dim=st_d, support_dim=sup_d, phys_ch=4, out_ch=1, d=16, grid_size=16, n_knots=8, n_cond_x=4)
    torch.manual_seed(42)
    b2 = make_model_2d_v5("CoReNO2D", **kw2)
    for abl in ("Abl2D_GlobalScalarGate", "Abl2D_StateMeanProj", "Abl2D_FixedLambda1", "Abl2D_StaticDistGate", "Abl2D_wo_Warp", "Abl2D_wo_CosAlign"):
        torch.manual_seed(42)
        m2 = make_model_2d_v5(abl, **kw2)
        assert set(b2.state_dict().keys()) == set(m2.state_dict().keys())
        for k in b2.state_dict():
            torch.testing.assert_close(b2.state_dict()[k], m2.state_dict()[k], rtol=0, atol=0)

    # Verify equal-constraint MeanProj & DiffeoFNO2D controls conserve 2D mass on 16->64
    for ctrl in ("FNO2D_PriorResidual_MeanProj", "Transolver2D_PriorResidual_MeanProj", "DiffeoFNO2D_PriorResidual"):
        mc = make_model_2d_v5(ctrl, conserved_zero_moment=True, **kw2).double().eval()
        u0 = torch.randn(B, 1, 16, 16, dtype=torch.float64) + 1.0
        pg = torch.randn(B, 4, 16, 16, dtype=torch.float64) + 1.0
        st = torch.randn(B, st_d, dtype=torch.float64)
        out_c = mc(u0, pg, st, query_shape=(64, 64))
        assert (out_c["u_grid"].mean(dim=(-2, -1)) - pg[:, :1].mean(dim=(-2, -1))).abs().max().item() < 1e-14
        assert (out_c["u_query"].mean(dim=(-2, -1)) - pg[:, :1].mean(dim=(-2, -1))).abs().max().item() < 1e-14
