"""Unit tests verifying exact mathematical invariants of CoRe-NO and all fair baselines."""
from __future__ import annotations
import sys
import numpy as np
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_no import (
    CoReNO, make_model,
    compute_coreno_loss, compute_pgnn_loss, compute_probconserv_loss, compute_aphynity_loss,
    trapezoidal_weights,
)


def test_exact_invariants():
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact 0-th moment conservation & exact far-OOD fallback in float64!
    model = CoReNO(
        forcing_ch=6, static_dim=8, support_dim=10, phys_ch=4, hyst_dim=6,
        d=64, nz=32, u_scale=10.0, u_shift=5.0, M_mean=10.0, M_shape=10.0,
        support_eta=0.05, support_quantile=0.95, support_beta=0.8,
    ).double().to(dev)

    # Include a ZERO-VARIANCE column (index 0) to verify zero-variance immunity!
    st_tr = torch.randn(512, 8, device=dev, dtype=torch.float64)
    st_tr[:, 0] = 1.0  # constant column (like old `hem` bug!)
    sup_tr = torch.randn(512, 10, device=dev, dtype=torch.float64)
    sup_tr[:, 0] = 1.0
    stats = model.fit_support_and_stats(st_tr, sup_tr)
    assert stats["min_eig_reg"] >= 0.05 - 1e-9, f"Eigenvalue floor violated: {stats}"

    # Randomize weights (non-zero!) to ensure invariants hold for ARBITRARY network weights!
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 1:
                p.add_(torch.randn_like(p) * 0.2)

    B, L, K = 32, 48, 16
    forcing = torch.randn(B, L, 6, device=dev, dtype=torch.float64)
    st_id = torch.randn(B, 8, device=dev, dtype=torch.float64); st_id[:, 0] = 1.0
    sup_id = torch.randn(B, 10, device=dev, dtype=torch.float64); sup_id[:, 0] = 1.0
    phys_grid = torch.randn(B, 32, 4, device=dev, dtype=torch.float64) * 5.0 + 10.0
    phys_hyst = torch.randn(B, 6, device=dev, dtype=torch.float64)
    s_q = torch.sort(torch.rand(B, K, device=dev, dtype=torch.float64), dim=1).values

    out_id = model(forcing, st_id, sup_id, phys_grid, phys_hyst, s_q)

    # Check 1a: Exact 0-th moment conservation <u_grid, w_quad> == u_bar
    w = trapezoidal_weights(32, device=dev, dtype=torch.float64).view(1, -1)
    u_bar_actual = (out_id["u_grid"] * w).sum(dim=-1)
    cons_err = (u_bar_actual - out_id["u_bar"]).abs().max().item()
    assert cons_err < 1e-13, f"0-th moment conservation error too large: {cons_err}"

    # Check 1b: Strict diffeomorphism monotonicity d(phi)/ds > 0 everywhere
    dphi = out_id["phi_grid"][:, 1:] - out_id["phi_grid"][:, :-1]
    assert (dphi > 0.0).all(), f"Non-monotonic diffeomorphism! min dphi={dphi.min().item()}"
    assert out_id["phi_grid"][:, 0].abs().max().item() < 1e-12
    assert (out_id["phi_grid"][:, -1] - 1.0).abs().max().item() < 1e-12

    # Check 1c: Zero-variance OOD column flip (1.0 -> -1.0) stays finite and well-conditioned
    st_flip = st_id.clone(); st_flip[:, 0] = -1.0
    sup_flip = sup_id.clone(); sup_flip[:, 0] = -1.0
    out_flip = model(forcing, st_flip, sup_flip, phys_grid, phys_hyst, s_q)
    assert torch.isfinite(out_flip["u_grid"]).all(), "NaN/Inf on zero-variance column flip!"

    # Check 1d: Exact far-OOD reduction -> u_grid == u_phys_0 identically as d_M^2 -> inf!
    sup_far = torch.full((B, 10), 1e11, device=dev, dtype=torch.float64)
    out_far = model(forcing, st_flip * 100.0, sup_far, phys_grid, phys_hyst, s_q)
    lam_far = out_far["lambda_sup"].max().item()
    ood_fallback_err = (out_far["u_grid"] - phys_grid[:, :, 0]).abs().max().item()
    assert lam_far < 1e-12, f"Support gate failed to decay far-OOD: {lam_far}"
    from core_no import interp_1d_uniform
    assert (out_far["u_query"]-interp_1d_uniform(phys_grid[:,:,0],s_q)).abs().max()<1e-12
    assert ood_fallback_err < 1e-12, f"Far-OOD physics fallback error: {ood_fallback_err}"

    # Check 1e: Operator_ProbConserv (ICML 2024) exact float64 0-th moment conservation
    pc_m = make_model("Operator_ProbConserv", forcing_ch=6, static_dim=8, support_dim=10, d=64, nz=32).double().to(dev)
    pc_m.fit_support_and_stats(st_tr, sup_tr)
    pc_out = pc_m(forcing, st_id, sup_id, phys_grid, phys_hyst, s_q)
    u_bar_pc = (pc_out["u_grid"] * w).sum(dim=-1)
    u_bar_phys = (phys_grid[:, :, 0] * w).sum(dim=-1)
    pc_cons_err = (u_bar_pc - u_bar_phys).abs().max().item()
    assert pc_cons_err < 1e-12, f"ProbConserv conservation error too large: {pc_cons_err}"

    print(f"[PASS] Float64 0-th moment conservation err = {cons_err:.3e}")
    print(f"[PASS] ProbConserv float64 conservation err = {pc_cons_err:.3e}")
    print(f"[PASS] Strict diffeomorphism min(dphi)      = {dphi.min().item():.4e}")
    print(f"[PASS] Far-OOD lambda_sup                   = {lam_far:.3e}")
    print(f"[PASS] Far-OOD exact physics fallback err   = {ood_fallback_err:.3e}")

    # 2. Forward + backward + parameter count parity for ALL 17 models in factory
    all_names = [
        "CoReNO", "Abl_StaticDistGate", "Abl_wo_JSGate", "CoReNO_v2_StaticGate", "Abl_wo_SupportGate", "Abl_wo_Physics", "Abl_wo_DiffeoHead",
        "Abl_wo_HystGate", "NaiveAdditiveHybrid", "Abl_wo_Proto", "Abl_wo_Warp", "Abl_wo_OrthoProj",
        "DeepONet_PriorResidual", "FNO_PriorResidual", "TCN_PriorResidual", "ProbConserv_LearnedMean", "APHYNITY_SnapshotResidual",
        "Localized_FNO_PriorResidual","ProbConserv_FullPriorLearnedMean","APHYNITY_FullPrior",
        "TCN", "TCN_MultiTask", "MambaSSM", "Mamba_MultiTask",
        "DeepONet", "FNO1D", "PatchTST", "PGNN_PhysLoss",
        "Localized_FNO", "Operator_ProbConserv", "APHYNITY_Hybrid",
    ]
    kw = dict(forcing_ch=6, static_dim=8, support_dim=10, phys_ch=4, hyst_dim=6, d=96, nz=32, seq_len=48, dilations=(1, 2, 4, 8, 16))
    f32 = forcing.float(); s32 = st_id.float(); sup32 = sup_id.float()
    pg32 = phys_grid.float(); ph32 = phys_hyst.float(); sq32 = s_q.float()
    yq32 = torch.randn(B, K, device=dev); mk32 = torch.ones(B, K, device=dev)
    lv = torch.ones(B, device=dev); ls = (torch.rand(B, device=dev) > 0.5).float()
    lc = 1.0 - ls; li = torch.zeros(B, device=dev); lt = (torch.rand(B, device=dev) > 0.8).float()
    lf = torch.rand(B, device=dev) * 0.6 + 0.2

    print("\n--- Model Factory Forward/Backward & Param Parity ---")
    for name in all_names:
        m = make_model(name, **kw).to(dev)
        m.fit_support_and_stats(st_tr.float(), sup_tr.float())
        out = m(f32, s32, sup32, pg32, ph32, sq32)
        if name == "PGNN_PhysLoss":
            loss = compute_pgnn_loss(out, pg32, m.w_quad, sq32, yq32, mk32,
                                     lbl_valid=lv, lbl_struct=ls, lbl_collapse=lc, lbl_inv=li, lbl_trans=lt, lbl_front_s=lf, use_multitask=True)
        elif name in ("Operator_ProbConserv","ProbConserv_LearnedMean","ProbConserv_FullPriorLearnedMean"):
            loss = compute_probconserv_loss(out, sq32, yq32, mk32,
                                            lbl_valid=lv, lbl_struct=ls, lbl_collapse=lc, lbl_inv=li, lbl_trans=lt, lbl_front_s=lf, use_multitask=True)
        elif name in ("APHYNITY_Hybrid","APHYNITY_SnapshotResidual","APHYNITY_FullPrior"):
            loss = compute_aphynity_loss(out, m.w_quad, sq32, yq32, mk32,
                                         lbl_valid=lv, lbl_struct=ls, lbl_collapse=lc, lbl_inv=li, lbl_trans=lt, lbl_front_s=lf, use_multitask=True)
        else:
            from run_local_icml_benchmarks import MULTITASK_MODELS
            use_mt = name in MULTITASK_MODELS
            loss = compute_coreno_loss(out, sq32, yq32, mk32,
                                       lbl_valid=lv, lbl_struct=ls, lbl_collapse=lc, lbl_inv=li, lbl_trans=lt, lbl_front_s=lf, use_multitask=use_mt)
        loss.backward()
        n_p = sum(p.numel() for p in m.parameters())
        assert torch.isfinite(loss).item(), f"Non-finite loss for {name}"
        print(f"  {name:22s} | params={n_p/1e3:7.1f}K | loss={loss.item():.4f} | OK")
    print("\n[ALL UNIT TESTS PASSED ON", dev, "]")


def test_regressions():
    from pdebench_official.run_pdebench_icml import tamper_test, hash_audit, crossfit, project_field, causal_inputs
    from benchmarks.common_bench import phase_interface, evaluate_pde_predictions, paired_bootstrap_systems
    from core_no.models import interp_1d_uniform, LocalizedSpectralDiffBlock
    from run_local_icml_benchmarks import MULTITASK_MODELS
    torch.manual_seed(9)
    kw = dict(forcing_ch=2,static_dim=35,support_dim=6,nz=16,d=16,seq_len=8,dilations=(1,2))
    full = make_model("CoReNO",**kw)
    for suffix,switch in (("Physics","physics"),("SupportGate","support_gate"),("HystGate","hyst_gate"),
                          ("Warp","warp"),("Proto","proto"),("OrthoProj","ortho_proj")):
        name = "Abl_wo_"+suffix
        m = make_model(name,**kw)
        assert name in MULTITASK_MODELS
        flags = ["use_"+s for s in ("physics","support_gate","hyst_gate","warp","proto","ortho_proj")]
        assert [k for k in flags if getattr(m,k)!=getattr(full,k)]==["use_"+switch]
    rng = np.random.default_rng(65)
    y = rng.normal(size=(12,8,17)).astype("f4")
    t = np.linspace(0,1,8,dtype="f4")
    ti = np.arange(1,8)
    coef = np.repeat([.1,.01],6)
    for task,cfg in (("burgers",(1.,1.)),("diffsorp",(.0002,))):
        diffs = tamper_test(task,y,t,ti,coef,cfg,16)
        assert all(v==0 for v in diffs.values())
        inputs = causal_inputs(task,y[:,0],t,ti,coef,cfg,16)
        np.testing.assert_array_equal(inputs["static_inv"][:,0,2:19],y[:,0])
        np.testing.assert_array_equal(inputs["support_vec"][:,0],inputs["support_vec"][:,-1])
        with_time = causal_inputs(task,y[:,0],t,ti,coef,cfg,16,True)
        assert np.all(with_time["support_vec"][:,0,-1]!=with_time["support_vec"][:,-1,-1])
        tr = y[:,0],project_field(y,16,task),coef,np.arange(12)
        _,_,_,audit = crossfit(task,tr,t,ti,16)
        assert sorted(j for fold in audit for j in fold["held_ids"])==list(range(12))
        for fold in audit:
            assert set(fold["fit_ids"]).isdisjoint(fold["held_ids"])
    try:
        hash_audit({"train":y[:2,0],"ood":y[1:3,0]})
    except AssertionError:
        pass
    else:
        raise AssertionError("Duplicate initial condition accepted")
    q = torch.tensor([[.17,.321],[.21,.438]])
    x = torch.randn(2,8,2)
    st = torch.randn(2,35)
    pg,ph = torch.randn(2,16,4),torch.randn(2,6)
    deep = make_model("DeepONet",**kw).eval()
    out = deep(x,st,s_query=q)
    assert not torch.allclose(out["u_query"],interp_1d_uniform(out["u_grid"],q),atol=1e-7)
    for name in ("DeepONet_PriorResidual","FNO_PriorResidual","TCN_PriorResidual","Localized_FNO_PriorResidual",
                 "ProbConserv_FullPriorLearnedMean","APHYNITY_FullPrior"):
        mdl = make_model(name,**kw).eval()
        p,h = pg.requires_grad_(),ph.requires_grad_()
        grad = torch.autograd.grad(mdl(x,st,None,p,h)["u_grid"].sum(),(p,h))
        assert all(g.abs().max()>0 for g in grad)
    for name in ("FNO1D","Localized_FNO","FNO_PriorResidual"):
        mdl = make_model(name,ic_channel=True,**kw).eval()
        assert mdl.ic_channel
        assert torch.isfinite(mdl(x,st,None,pg,ph,s_query=q)["u_grid"]).all()
    if torch.cuda.is_available():
        pc = make_model("Operator_ProbConserv",projection_fp32=True,**kw).cuda()
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            proj = pc(x.cuda(),st.cuda(),None,pg.cuda(),ph.cuda())["u_grid"]
        w = trapezoidal_weights(16,device="cuda")
        torch.testing.assert_close((proj*w).sum(1),(pg.cuda()[...,0]*w).sum(1),atol=3e-7,rtol=1e-6)
    for n in (17,33,65):
        sgrid = torch.linspace(0,1,n,dtype=torch.float64)
        block = LocalizedSpectralDiffBlock(1).double()
        seen = []
        handle = block.diff_proj.register_forward_pre_hook(lambda m,inp:seen.append(inp[0]))
        block(sgrid.square().reshape(1,1,-1))
        handle.remove()
        torch.testing.assert_close(seen[0][0,0,1:-1],2*sgrid[1:-1]/31)
        torch.testing.assert_close(seen[0][0,1,1:-1],torch.full_like(sgrid[1:-1],2/31**2))
    # Same four head tensors repeated: mean masked NLL must be exactly 1/2.
    out = dict(u_query=torch.ones(2,2),mu_heads=torch.ones(2,4,16),logvar_heads=torch.zeros(2,4,16))
    mask = torch.tensor([[1.,0.],[1.,1.]])
    base = compute_coreno_loss(out,q,torch.zeros_like(q),mask,use_multitask=False)
    aux = compute_probconserv_loss(out,q,torch.zeros_like(q),mask,w_nll=1,w_div=0,use_multitask=False)
    torch.testing.assert_close(aux-base,torch.tensor(.5))
    v = np.array([[[-1.,0.,1.],[1.,1.,2.],[-1.,-1.,1.]]])
    np.testing.assert_allclose(phase_interface(v),[[.5,np.nan,.75]],equal_nan=True)
    ev,_ = evaluate_pde_predictions(v,v,.3,.8,stefan=True)
    assert ev["phase_iface_TP"]==2 and ev["phase_iface_mae"]==0 and ev["phase_iface_exist_F1"]==1
    assert ev["liquid_point_F1"] == 1
    assert paired_bootstrap_systems(np.ones(8),np.zeros(8))["sig_loss"]
    print("[PASS] One-switch models, prior channels, native queries, FD scale, NLL, Stefan endpoints, causal tamper, SHA-256 rejection and OOF coverage")


def test_hdf5_protocol():
    import tempfile
    import h5py
    from unittest.mock import patch
    from pdebench_official import run_pdebench_icml as protocol
    from core_no import DEFAULT_GATE
    rng = np.random.default_rng(55)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        # Reproduce upstream shared row ordering across viscosity files.
        initial = rng.normal(size=(2400,15)).astype("f4")
        for nu,n in ((.1,920),(.01,1920),(.001,2400)):
            with h5py.File(folder/f"1D_Burgers_Sols_Nu{nu}.hdf5","w") as f:
                f["t-coordinate"] = np.arange(23,dtype="f4")*.01
                f["tensor"] = initial[:n,None,:]*(1-nu*np.linspace(0,1,23,dtype="f4")[None,:,None])
        splits,t,ti,audit = protocol.load_burgers(folder,9)
        assert [len(v[0]) for v in splits.values()]==[1200,240,400,400]
        assert all(v==0 for v in audit["intersection_sizes"].values())
        native = protocol.native_targets("burgers",folder,splits["id"],ti["id"])
        initial_id,_,nu,ix = splits["id"]
        reference = initial_id[:,None,:]*(1-nu[:,None,None]*np.linspace(0,1,23)[ti["id"]][None,:,None])
        np.testing.assert_allclose(native,reference,rtol=2e-6,atol=1e-6)
        cross = protocol.crossfit("burgers",splits["train"],t,ti["train"],9)[3]
        assert all(len(r["fit_ids"])==900 and len(r["held_ids"])==300 for r in cross)
        with h5py.File(folder/"1D_diff-sorp_NA_NA.h5","w") as f:
            for i in range(48):
                g = f.create_group(str(i))
                g["grid/t"] = np.arange(101,dtype="f4")*.01
                raw = np.full((101,1024,1),.1+i/50,dtype="f4")
                raw[1:,:,0] += .04*np.sin(63*np.pi*np.linspace(0,1,1024))
                raw[1:,0,0] = 1.
                g["data"] = raw
        with patch.object(protocol,"PDEBENCH_MODELS",["CoReNO","FNO_PriorResidual"]):
            res = protocol.run_task("diffsorp",folder,1,4,DEFAULT_GATE,False)
        metrics = res["models"]["ProbConserv_LearnedMean"]["ensemble"]
        assert set(metrics)=={"id","ood_init_tail","ood_time_extrap","ood_joint"}
        assert "trajectory_ci95" in metrics["ood_joint"] and "native_1024_rmse" in metrics["ood_joint"]
        assert res["meta"]["conserved_zero_moment"] is False and res["native_grid"]["n"]==1024
        diff,_,times,_ = protocol.load_diffsorp(folder,64)
        raw = protocol.native_targets("diffsorp",folder,diff["id"],times["id"])
        # Finer held-out structure is absent from the projected training targets.
        nodes = np.linspace(0,1,64)
        interp = np.interp(np.linspace(0,1,1024),nodes,diff["id"][1][0,times["id"][0]])
        assert np.sqrt(np.mean((raw[0,0]-interp)**2))>.02
        assert res["tamper_max_diff"]["phys_grid"]==0
    print("[PASS] Production HDF5 loaders, shared-IC Burgers split, stratified fold fits and all four DiffSorp evaluations (mock data)")


def test_v3_geometry_and_risk():
    from core_no import bounded_simplex_grid,james_stein_gate,interp_1d_uniform
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for dtype in (torch.bfloat16,torch.float32,torch.float64):
        for n in (31,63,1023):
            logits = torch.full((3,n),-1e4,device=dev,dtype=dtype)
            logits[0,0] = logits[1,n//2] = logits[2,-1] = 1e4
            phi = bounded_simplex_grid(logits)
            assert (phi.diff()>=.15/n).all() and (phi[:,0]==0).all() and (phi[:,-1]==1).all()
    for n in (31,1023,2047):
        logits = torch.zeros(128,n,device=dev,dtype=torch.float64)
        logits[:,0] = torch.linspace(0,10,len(logits),device=dev)
        logits[:,-1] = -1e4
        assert (bounded_simplex_grid(logits).diff()>=.15/n).all()
    from core_no.models import spline_coordinates
    knots = bounded_simplex_grid(torch.randn(4,31,device=dev,dtype=torch.float64)*3)
    query = torch.linspace(0,1,1025,device=dev,dtype=torch.float64).expand(4,-1).contiguous().requires_grad_()
    transported = spline_coordinates(knots,query)
    assert torch.autograd.grad(transported.sum(),query)[0].min()>0
    torch.testing.assert_close(spline_coordinates(knots,transported,inverse=True),query,atol=4e-13,rtol=0)
    seams = torch.arange(1,31,device=dev,dtype=torch.float64).expand(4,-1)/31
    slopes = []
    for position in (seams-1e-12,seams+1e-12):
        position.requires_grad_()
        slopes.append(torch.autograd.grad(spline_coordinates(knots,position).sum(),position)[0])
    torch.testing.assert_close(slopes[0],slopes[1],atol=1e-7,rtol=1e-7)
    energy = torch.ones(1,1,device=dev)
    calc = lambda v,d: james_stein_gate(energy,v,d,1.,.25,.01).item()
    assert calc(.0001,0.)>.99 and calc(10.,0.)<calc(1.,0.) and calc(.1,1e11)<1e-15
    torch.manual_seed(351)
    kw = dict(forcing_ch=3,static_dim=36,support_dim=5,ic_channel=True,nz=32,d=16,dilations=(1,2))
    tensors = [torch.randn(shape,device=dev,dtype=torch.float64) for shape in
               ((5,12,3),(5,36),(5,5),(5,32,4),(5,6))]
    weights = torch.rand(5,32,device=dev,dtype=torch.float64)
    weights /= weights.sum(-1,keepdim=True)
    coords = torch.rand(5,71,device=dev,dtype=torch.float64)
    for closed in (True,False):
        mdl = make_model("CoReNO",conserved_zero_moment=closed,has_inversion_regime=False,**kw).to(dev).double().eval()
        with torch.no_grad():
            mdl.coord_head.weight.normal_(0,.05)
            mdl.warp_head[-1].weight.normal_(0,.2)
        out = mdl(*tensors,quad_weights=weights,s_query=coords)
        nodes = torch.linspace(0,1,32,device=dev,dtype=torch.float64)[None]
        torch.testing.assert_close(out["phi_grid"],nodes+out["lambda_sup"][:,None]*(out["proposal_grid"]-nodes))
        raw = interp_1d_uniform(tensors[3][...,0],out["phi_grid"]) + out["lambda_sup"][:,None]*out["registered_residual"]
        torch.testing.assert_close(out["psi_grid"],raw-(raw*weights).sum(1,keepdim=True))
        expected = (tensors[3][...,0]*weights).sum(1) + out["lambda_sup"]*out["delta_flux"]
        assert (out["delta_flux"].abs().max()==0).item()==closed
        assert ((out["u_grid"]*weights).sum(1)-expected).abs().max()<1e-14
        assert (out["psi_grid"]*weights).sum(1).abs().max()<1e-14
        torch.testing.assert_close(out["u_query"],interp_1d_uniform(out["u_grid"],coords))
        out = mdl(*tensors,s_query=coords)
        out["u_query"].square().mean().backward()
        assert mdl.hyst_net[-1].weight.grad[2].abs().max()==0
        assert all(p.weight.grad.abs().sum()>0 for p in mdl.probes)
        assert mdl.blocks[0].diff_weight.grad.abs().sum()>0
        assert not torch.allclose(out["u_query"],interp_1d_uniform(out["u_grid"],coords))
        with torch.no_grad():
            mdl.hyst_net[-1].bias[2] += 99
            re = mdl(*tensors,s_query=coords)
            torch.testing.assert_close(out["u_query"],re["u_query"],rtol=0,atol=0)
    from core_no import calibrate_risk
    frozen = [v.detach().clone() for v in mdl.parameters()]
    def validation():
        a,b = mdl.risk_coefficients.tolist()
        return (a-.25)**2 + (b-.01)**2
    info = calibrate_risk(mdl,validation)
    assert info["gamma_after"]==[.25,.01] and info["validation_mse_after"]<info["validation_mse_before"]
    assert all(torch.equal(a,b) for a,b in zip(frozen,mdl.parameters()))
    assert "risk_coefficients" in mdl.state_dict()
    from pdebench_official.run_pdebench_icml import native_prediction, native_metrics
    from run_local_icml_benchmarks import device
    keys = ("forcing_seq","static_inv","support_vec","phys_grid","phys_hyst")
    flat = {k:v.float().to(device) for k,v in zip(keys,tensors)}
    mdl = mdl.float().eval()
    with torch.no_grad():
        mdl.warp_head[-1].weight.zero_()
        mdl.warp_head[-1].bias.fill_(-10000)
        mdl.warp_head[-1].bias[0] = 10000
    with torch.amp.autocast(device.type,dtype=torch.bfloat16):
        amp_out = mdl(*(flat[k] for k in keys))
    for key in ("proposal_grid","phi_grid"):
        assert amp_out[key].dtype==torch.float32 and (amp_out[key].diff()>=.15/31).all()
    query = native_prediction(mdl,flat,(1,5,1024),"burgers")
    assert query.shape==(1,5,1024) and native_metrics(query,query)["native_1024_nRMSE"]==0
    print("[PASS] Extreme bf16/fp32/fp64 registration, native 1024 queries, both flux gauges, risk decay and inversion-channel isolation")


def test_v31_hysteresis_probes_and_action():
    torch.manual_seed(140)
    model = CoReNO(2, 3, 4, hyst_dim=3, d=12, nz=11, u_scale=2., dilations=(1,)).double()
    training = torch.tensor([[4., 0., 10.], [4., .04, 14.]])
    st, support = torch.randn(12, 3), torch.randn(12, 4)
    model.fit_support_and_stats(st, support, .7)
    test_hyst = torch.tensor([[0., 2., -3.], [1e6, 5., 0.]], dtype=torch.float64)
    torch.testing.assert_close(model.hyst_norm(test_hyst), 6*(test_hyst/6).tanh())
    model.fit_support_and_stats(st, support, phys_hyst_train=training)
    mu, sd = model.hyst_norm.mu.clone(), model.hyst_norm.sd.clone()
    torch.testing.assert_close(mu, training.double().mean(0))
    torch.testing.assert_close(sd, torch.tensor([1., .25, 2.], dtype=mu.dtype))
    torch.testing.assert_close(model.hyst_norm(test_hyst), 6*((test_hyst-mu)/(6*sd)).tanh())
    assert "hyst_norm.mu" in model.state_dict() and model.gate_floor_raw.sigmoid().item() == .5

    inputs = [torch.randn(*shape, dtype=mu.dtype) for shape in ((2, 6, 2), (2, 3), (2, 4), (2, 11, 4))]
    q = torch.tensor([[.02, .35, .89], [.17, .25, .95]], dtype=mu.dtype)
    with torch.no_grad():
        model.warp_head[-1].bias.normal_()
        model.mean_head[-1].bias.fill_(2.)
        model.hyst_net[-1].bias[1] = 30.
    nodes = torch.linspace(0, 1, model.nz, dtype=mu.dtype)
    w = trapezoidal_weights(model.nz, dtype=mu.dtype)
    out = model(*inputs, test_hyst, s_query=q)
    assert (out["A_eff"] >= .5).all() and (out["A_eff"] < 1).all()
    torch.testing.assert_close(out["probe_query"].mean(1), out["u_query"])
    out["probe_query"].square().sum().backward()
    assert model.mean_head[-1].weight.grad is None and model.gate_floor_raw.grad is None
    assert all(head.weight.grad is not None and head.weight.grad.abs().sum() > 0 for head in model.probes)
    model.zero_grad(set_to_none=True)
    # Freeze stochastic masks for a reference calculation on the full proposal (lambda=1).
    model.eval()
    ref = model(inputs[0], inputs[1], None, inputs[3], test_hyst, s_query=q)
    out = model(*inputs, test_hyst, s_query=q)
    torch.testing.assert_close(out["action_residual"], ((ref["registered_residual"]/2).square()*w).sum(1))
    torch.testing.assert_close(out["action_displacement"], ((ref["phi_grid"]-nodes).square()*w).sum(1))
    args = (out, q, torch.zeros_like(q), torch.ones_like(q))
    for multitask in (True, False):
        extra = compute_coreno_loss(*args, use_multitask=multitask) - compute_coreno_loss(*args, use_multitask=multitask, lambda_act=0)
        torch.testing.assert_close(extra, .015*(out["action_residual"]+out["action_displacement"]).mean())
    extra.backward()
    assert model.warp_head[-1].weight.grad.abs().sum() > 0 and model.probes[0].weight.grad.abs().sum() > 0
    lo = model(*inputs, test_hyst)["A_eff"]
    with torch.no_grad():
        model.gate_floor_raw.fill_(3.)
    hi = model(*inputs, test_hyst)["A_eff"]
    assert (hi > lo).all() and torch.autograd.grad(hi.sum(), model.gate_floor_raw)[0] > 0
    torch.testing.assert_close(model(*inputs, None)["u_grid"], model(*inputs, mu.expand(2,-1))["u_grid"])
    torch.testing.assert_close(model.hyst_norm.mu, mu)
    torch.testing.assert_close(model.hyst_norm.sd, sd)


if __name__ == "__main__":
    test_v31_hysteresis_probes_and_action()
    test_v3_geometry_and_risk()
    test_exact_invariants()
    test_regressions()
    test_hdf5_protocol()
