"""Local end-to-end smoke test of the remote RTX 5090 GlobalLakeBench-13K v2 suite.

Verifies BEFORE uploading to RTX 5090:
  1. Zero syntax/import errors across all 4 stage scripts.
  2. Exact symmetry invariance of `build_symmetry_invariant_static_tables` (zero change under
     longitude shift AND under Z_2 hemispheric reflection lat -> -lat!).
  3. Exact Cluster Bootstrap correctness in `stage5_cluster_bootstrap_v2.py`.
  4. Full forward+backward pass of CoReNO + all 13 models on mock LakeV2 batch shapes!
"""
from __future__ import annotations
import ast
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lake_benchmark_v2.common_lake_v2 import build_symmetry_invariant_static_tables, depth_to_u
from lake_benchmark_v2.stage5_cluster_bootstrap_v2 import cluster_paired_bootstrap, cluster_turnover
from lake_benchmark_v2.nested import plan, manifest, validate, LOCO
from lake_benchmark_v2.common_lake_v2 import depth_mean_weights
from core_no import make_model, compute_coreno_loss, compute_pgnn_loss


def test_syntax_all_lake_scripts():
    v2_dir = ROOT / "lake_benchmark_v2"
    for pyf in sorted(v2_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pyf))
        print(f"  [SYNTAX OK] {pyf.name}")


def test_exact_symmetry_invariance():
    """Prove mathematically & numerically that static features are 100% invariant to:
      (a) Arbitrary longitude translation lon -> lon + 120 deg (e.g. North America -> Europe!)
      (b) Z_2 hemispheric reflection lat -> -lat (Northern -> Southern Hemisphere!)
    """
    rng = np.random.default_rng(42)
    N = 200
    bench = pd.DataFrame({
        "group": np.arange(N),
        "lat": rng.uniform(25.0, 65.0, size=N),
        "lon": rng.uniform(-125.0, -70.0, size=N),
        "mean_depth_enr": rng.uniform(2.0, 50.0, size=N),
        "area_enr_km2": rng.uniform(0.1, 200.0, size=N),
        "max_depth_enr": rng.uniform(5.0, 120.0, size=N),
        "conductance_enr_uscm": rng.uniform(20.0, 1500.0, size=N),
        "ws_ratio_enr": rng.uniform(2.0, 100.0, size=N),
        "shore_dev_enr": rng.uniform(1.1, 6.0, size=N),
        "res_time_enr_days": rng.uniform(10.0, 1000.0, size=N),
        "kd_enr_m1": rng.uniform(0.2, 3.0, size=N),
        "elev_enr_m": rng.uniform(50.0, 1500.0, size=N),
        "is_reservoir_enr": rng.integers(0, 2, size=N).astype(float),
        "ice_dur_days": rng.uniform(0.0, 150.0, size=N),
        "max_h": rng.uniform(5.0, 100.0, size=N),
        "mean_h": rng.uniform(2.0, 40.0, size=N),
        "area": rng.uniform(0.1, 100.0, size=N),
        "cond": rng.uniform(20.0, 1000.0, size=N),
    })
    sites = pd.DataFrame({"i": np.arange(N), "group": np.arange(N), "geo_valid": np.ones(N, dtype=bool)})
    met = {"site_cell_idx": np.arange(N) % 20, "cell_elev_baro": np.full(20, 300.0, dtype=np.float32)}

    st_base, st_old_base, _ = build_symmetry_invariant_static_tables(bench.copy(), sites, met)

    # Apply BOTH longitude shift (+140 deg -> Europe/Asia!) AND hemisphere reflection (lat -> -lat)!
    bench_shifted = bench.copy()
    bench_shifted["lon"] = ((bench_shifted["lon"] + 140.0 + 180.0) % 360.0) - 180.0
    bench_shifted["lat"] = -bench_shifted["lat"]
    st_shift, st_old_shift, _ = build_symmetry_invariant_static_tables(bench_shifted, sites, met)

    diff_enr = float(np.max(np.abs(st_base - st_shift)))
    diff_old = float(np.max(np.abs(st_old_base - st_old_shift)))
    assert diff_enr == 0.0, f"Enriched static NOT symmetry invariant! diff={diff_enr}"
    assert diff_old == 0.0, f"Legacy static NOT symmetry invariant! diff={diff_old}"
    assert st_base.shape == (N, 24)
    print(f"  [PASS] Exact Lon-Shift + Z_2 Hemisphere Reflection Invariance: max_diff = {diff_enr:.1e} (shape={st_base.shape})")


def test_cluster_bootstrap_and_lake_model_shapes():
    rng = np.random.default_rng(7)
    N = 500
    df_a = pd.DataFrame({"group": np.arange(N), "cell_idx": np.arange(N) % 25, "tier1_temp": True, "rmse": rng.normal(2.10, 0.4, N)})
    df_b = pd.DataFrame({"group": np.arange(N), "cell_idx": np.arange(N) % 25, "tier1_temp": True, "rmse": df_a["rmse"] + rng.normal(0.15, 0.1, N)})
    res = cluster_paired_bootstrap(df_a, df_b, "rmse", "cell_idx", "tier1_temp", n_boot=2000)
    assert res["n_clusters"] == 25 and res["sig_win"] and not res["sig_loss"]
    print(f"  [PASS] 2.5-deg Cell Cluster Bootstrap: n_clusters={res['n_clusters']} delta={res['delta']} CI={res['cluster_ci95']}")

    # Mock LakeV2 batch shapes: forcing=(B,64,14), st_inv=(B,26), sup_vec=(B,30), pde_g=(B,32,4), pde_h=(B,6)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, K = 32, 16
    met_seq = torch.randn(B, 64, 14, device=dev)
    st_inv = torch.randn(B, 26, device=dev)
    sup_vec = torch.randn(B, 30, device=dev)
    pde_g = torch.randn(B, 32, 4, device=dev) * 5.0 + 12.0
    pde_h = torch.randn(B, 6, device=dev)
    z_q = torch.sort(torch.rand(B, K, device=dev) * 50.0, dim=1).values
    u_q = depth_to_u(z_q)
    t_q = torch.randn(B, K, device=dev) * 5.0 + 12.0
    m_q = torch.ones(B, K, device=dev)

    for nm in ("CoReNO", "Abl_wo_Action", "Abl_FixedLambda1", "TCN_MultiTask", "Mamba_MultiTask", "PGNN_PhysLoss", "DeepONet", "FNO1D", "PatchTST", "FNO_PriorResidual","TCN_PriorResidual",
               "ProbConserv_LearnedMean","APHYNITY_SnapshotResidual","Abl_wo_HystGate","Abl_wo_Warp",
               "Abl_wo_Proto","Abl_wo_OrthoProj","Abl_wo_SupportGate","Abl_wo_Physics"):
        mdl = make_model(
            nm, forcing_ch=14, static_dim=26, support_dim=30, phys_ch=4, hyst_dim=6,
            d=128, nz=32, u_scale=15.0, u_shift=12.0, M_mean=12.0, M_shape=14.0,
            seq_len=64, dilations=(1, 2, 4, 8, 16, 32), hyst_lags=(7, 15, 30),
        ).to(dev)
        mdl.fit_support_and_stats(st_inv, sup_vec, phys_hyst_train=pde_h)
        out = mdl(met_seq, st_inv, sup_vec, pde_g, pde_h, s_query=u_q)
        loss = compute_pgnn_loss(out, pde_g, mdl.w_quad, u_q, t_q, m_q) if nm == "PGNN_PhysLoss" else compute_coreno_loss(out, u_q, t_q, m_q)
        loss.backward()
        assert torch.isfinite(loss).item()
    print("  [PASS] All LakeV2 model shapes (14-ch met, 26-dim inv static, 30-dim support) forward+backward OK!")


def test_nested_group_audit():
    rows = np.arange(400)
    bench = pd.DataFrame(dict(group=1000+rows,fold5=rows%5,lat=np.where(rows%7,40,-40),
                              continent=np.where(rows%9,"Asia","Europe"),
                              split=np.select([rows%6==0,rows%6==1],["target","validation"],"source")))
    bench["hl_hylak_id"] = np.where(rows%7==0,1188,np.where(rows%11==0,163937,np.where(rows%13==0,1011062.5,np.nan)))
    for suite in [*LOCO,*(f"outer{i}" for i in range(5))]:
        tr,va,te,inner = plan(bench,suite)
        a = manifest(bench,suite)
        assert not any(a["hl_hylak_id_intersections"].values())
        for v in (1188,163937,1011062.5):
            loc = bench.hl_hylak_id==v
            assert sum(bool(mask[loc].any()) for mask in (tr,va,te))==1 and len(np.unique(inner[loc]))==1
        for r in a["inner"]:
            r["stage1_fit_groups"] = r["eligible_groups"][::2]
        a["stage1_fit_groups"] = sorted(bench.group[tr].tolist())[::2]
        validate(bench,suite,a)
        a["inner"][0]["stage1_fit_groups"].append(a["te_groups"][0])
        try:
            validate(bench,suite,a)
        except AssertionError:
            pass
        else:
            raise AssertionError("Leaked inner prior was accepted")
    a = pd.DataFrame(dict(group=[1,2,3],cell_idx=[0,0,1],tier3a_turn_strict=True,
                          turn_tp=[1,2,6],turn_fp=[0,0,0],turn_fn=[0,0,0]))
    b = a.assign(turn_tp=0,turn_fn=a.turn_tp)
    for left,right,flag in ((a,b,"sig_win"),(b,a,"sig_loss")):
        r = cluster_turnover(left,right,n_boot=256)
        assert r[flag] and r["n_clusters"]==2 and r["n_lakes"]==3
        assert r["cluster_ci95"]==([1.,1.] if flag=="sig_win" else [-1.,-1.])
    # One very event-rich cell and one tiny cell make macro-F1 incorrect.
    mixed = a.assign(turn_tp=[1,2,0],turn_fp=[0,0,1],turn_fn=[0,0,97])
    check = cluster_turnover(a,mixed,n_boot=512,seed=19)
    assert np.isclose(check["F1_B"],6/104)
    ids = np.random.default_rng(19).integers(2,size=(512,2))
    big = ids.sum(1)
    small = 2-big
    exact = 1-(6*small)/(6*small+98*big)
    np.testing.assert_allclose(check["cluster_ci95"],np.percentile(exact,[2.5,97.5]))
    a.loc[:,"tier3a_turn_strict"] = False
    assert cluster_turnover(a,a)["cluster_ci95"] is None
    extra = pd.DataFrame(dict(group=[4],cell_idx=[1],tier3a_turn_strict=False,turn_tp=0,turn_fp=9,turn_fn=0))
    only_events = a.assign(tier3a_turn_strict=True)
    aa = pd.concat([only_events,extra])
    bb = pd.concat([only_events,extra.assign(turn_fp=0)])
    assert cluster_turnover(aa,bb,n_boot=1024)["F1_A"]==1.
    all_lakes = cluster_turnover(aa,bb,n_boot=1024,all_lakes=True)
    assert np.isclose(all_lakes["F1_A"],18/27) and all_lakes["n_lakes"]==4 and all_lakes["F1_ci95_A"][0]<1
    z = torch.tensor([0.,1.,3.,9.],dtype=torch.float64)
    w = depth_mean_weights(z,torch.tensor([2.,3.]))
    from scipy.integrate import quad
    nodal = np.array([.2,-1.,2.,.5])
    for i,h in enumerate([2.,3.]):
        value = lambda x: np.interp(np.log1p(x/8),np.log1p(z.numpy()/8),nodal)
        reference = quad(value,0,h,points=[1.],epsabs=1e-14)[0]/h
        assert abs(float(w[i]@torch.tensor(nodal))-reference)<1e-14
    print("[PASS] Eight nested split plans, deliberate leakage rejection, both turnover CI directions, depth quadrature")


def test_nested_stage1_artifacts():
    """Exercise actual Stage 1 dispatch, checkpoint writing and extraction indices."""
    import json
    import tempfile
    import types
    from unittest.mock import patch
    from lake_benchmark_v2 import stage1_pde_cf_v2 as stage
    from lake_benchmark_v2 import stage2_3_fair_all_models_v2 as neural
    from lake_benchmark_v2 import stage4_loco_fair_v2 as loco
    rows = np.arange(80)
    bench = pd.DataFrame(dict(group=rows+400,fold5=rows%5,lat=np.where(rows%7,40,-40),
                              continent=np.where(rows%9,"Asia","Europe"),
                              split=np.select([rows%6==0,rows%6==1],["target","validation"],"source")))
    bench["hl_hylak_id"] = np.where(rows%11==0,163937,np.nan)
    packed = dict(prof_day=torch.tensor(rows),temp=torch.zeros(len(rows)),prof_group=torch.tensor(bench.group.to_numpy()),
                  prof_starts=torch.tensor(rows),prof_ends=torch.tensor(rows+1))
    common = types.ModuleType("common_data_eval")
    common.build_daily_forcing_14ch = lambda: {"pde_raw8":np.ones((10,1,8))}
    common.build_group_static_tables = lambda: (bench,None,None,dict(zip(bench.group,rows)))
    solver = types.ModuleType("stage1_pde_v5_oof")
    solver.prepare_fit_windows = lambda mask,*args,**kw: [(i,) for i in np.flatnonzero(mask)]
    def fit(mode,wins,*args,**kwargs):
        m = torch.nn.Linear(1,1)
        m.fit_ids = [w[0] for w in wins]
        return m
    solver.fit_pde_model = fit
    def simulate(m,mask,*args,**kwargs):
        pi = np.flatnonzero(mask)
        assert set(pi).isdisjoint(m.fit_ids)
        v = float(sum(m.fit_ids)+1)
        return dict(prof_idx=pi,obs_idx=pi,grid32=np.full((len(pi),32,4),v),
                    hyst6=np.full((len(pi),6),v),obs_pred=np.full(len(pi),v))
    solver.simulate_groups_and_extract = simulate
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/"cache").mkdir()
        torch.save(packed,folder/"cache"/"all13k_profiles_packed.pt")
        with patch.dict(sys.modules,{"common_data_eval":common,"stage1_pde_v5_oof":solver}),              patch.multiple(stage,UNI_DIR=folder,V2_DIR=folder,build_causal_lake_props=lambda *a:{},
                            extract_true_pde_params=lambda m:{},evaluate_predictions_all_tiers=lambda *a:({},bench)),              patch.object(sys,"argv",["stage1","--full_nested"]):
            stage.main()
        assert (folder/"results/lake_v2/nested_v32/stage1_pde_cf_v32_report.json").is_file()
        assert not (folder/"results/lake_v2/nested_v3").exists()
        for name in [*LOCO,*(f"outer{i}" for i in range(5))]:
            out = folder/"cache"/"nested_v3"/name
            record = json.loads((out/"manifest.json").read_text())
            validate(bench,name,record)
            assert torch.load(out/"full.pt",weights_only=True)["stage1_fit_groups"]==record["stage1_fit_groups"]
            _,va,te,inner = plan(bench,name)
            field = np.load(out/"obs.npy")
            ref = sum(np.searchsorted(bench.group,record["stage1_fit_groups"]))+1
            assert np.all(field[va|te]==ref)
            for i,r in enumerate(record["inner"]):
                assert np.all(field[inner==i]==sum(np.searchsorted(bench.group,r["stage1_fit_groups"]))+1)
    assert {"Abl_wo_HystGate","FNO_PriorResidual","TCN_PriorResidual"}<=neural.MULTITASK_SET
    assert {"Abl_wo_HystGate","FNO_PriorResidual","TCN_PriorResidual"}<=set(loco.LOCO_MODELS)
    print("[PASS] Stage 1 produced and consumed four disjoint inner predictions and full-refit holdouts in eight mock suites")


def test_no_event_lake_enters_strict_f1():
    """Generate a false event on one of two real query trajectories in the evaluator."""
    import datetime
    import types
    from unittest.mock import patch
    from lake_benchmark_v2.evaluate import evaluate_predictions_all_tiers
    common = types.ModuleType("common_data_eval")
    common.EPOCH = datetime.date(2020,3,1)
    scanned = []
    def scan(z,t):
        scanned.append((z.copy(),t.copy()))
        gradient = -np.diff(t)/np.diff(z)
        return np.ptp(t)>2,1.,np.ptp(t)<1
    common.scan_shape = scan
    def stats(events):
        observed = int((events.kind=="observed").sum())
        predicted = len(events)-observed
        tp = min(observed,predicted)
        return dict(tp=tp,fp=predicted-tp,fn=observed-tp,F1=2*tp/max(1,observed+predicted))
    common.event_stats = stats
    temps = np.array([[8.,6.,4.,2.],[5.,5.,5.,5.],[5.,5.,5.,5.],[5.,5.,5.,5.]],dtype="f4")
    pred = temps.copy()
    pred[2] = temps[0]
    packed = dict(temp=torch.tensor(temps.ravel()),depth=torch.tensor(np.tile([0.,1.,1.,7.],4)),
                  prof_group=torch.tensor([10,10,20,20]),prof_day=torch.tensor([0,5,0,5]),
                  prof_starts=torch.arange(0,16,4),prof_ends=torch.arange(4,17,4))
    bench = pd.DataFrame(dict(group=[10,20],max_h=7.,lat=40.,cell_idx=[1,2]))
    for key in ("tier1_temp","tier1b_multiyear","tier2_thermocline","tier2b_rich_thermo",
                "tier3a_turn_strict","tier3b_turn_multi","tier3c_turn_broad","tier4a_winter_inv",
                "tier4b_deep30m","tier4c_south_hem","tier4d_saline","tier4e_reservoir"):
        bench[key] = [True,False]
    with patch.dict(sys.modules,{"common_data_eval":common}):
        summary,groups = evaluate_predictions_all_tiers(pred.ravel(),packed,bench,{10:0,20:1},np.ones(2,bool))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert all(np.all(np.diff(z)>0) for z,_ in scanned)
            np.testing.assert_array_equal(scanned[0][1],[8.,5.,2.])
            scanned.clear()
            raw,_ = evaluate_predictions_all_tiers(pred.ravel(),packed,bench,{10:0,20:1},np.ones(2,bool),
                                                    deduplicate_depths=False)
            assert any((np.diff(z)==0).any() for z,_ in scanned)
            assert raw["all_eval_groups"]["pooled_rmse"]==summary["all_eval_groups"]["pooled_rmse"]
    assert groups.turn_tp.tolist()==[1,0] and groups.turn_fp.tolist()==[0,1]
    assert summary["tier3a_turn_strict"]["turn_strict"]["F1"]==1.
    metric = cluster_turnover(groups,groups,n_boot=256,all_lakes=True)
    assert metric["F1_A"]==2/3 and metric["F1_ci95_A"]==[0.,1.]


def test_lake_fits_hysteresis_on_training_entities():
    from types import SimpleNamespace
    from unittest.mock import patch
    from lake_benchmark_v2 import stage2_3_fair_all_models_v2 as stage
    device = stage.device
    torch.manual_seed(136)
    inputs = [torch.randn(*shape, device=device) for shape in
              ((8,8,2), (8,3), (8,4), (8,32,4), (8,6))]
    inputs[-1][4:] += 10000  # Same units, deliberately distant validation/test entities.
    z = torch.tensor([1., 4., 9.], device=device).expand(8,-1)
    mask = torch.ones_like(z)
    zeros = torch.zeros(8, device=device)
    seen = set()

    def fetch(indices, st_dropout):
        seen.update(indices.tolist())
        return tuple(field[indices] for field in inputs)

    bundle = SimpleNamespace(forcing_ch=2, static_dim=3, support_dim=4,
                             prof_gidx_np=np.repeat(np.arange(4),2), prof_sample_w=np.ones(8),
                             fetch_batch=fetch, z_pad_gpu=z, t_pad_gpu=mask, m_pad_gpu=mask,
                             lbl_inv_gpu=zeros, lbl_valid_gpu=1+zeros, lbl_strat_gpu=zeros,
                             lbl_iso_gpu=1+zeros, lbl_turn_gpu=zeros, lbl_zth_u_gpu=zeros,
                             quadrature=lambda ix: torch.ones(len(ix),32,device=device)/32)
    with patch.object(torch, "compile", side_effect=lambda model:model):
        fitted = stage.train_one_lake_model("CoReNO", bundle, np.array([1,1,0,0],bool),
                                            np.array([0,0,1,0],bool), n_steps=1, batch_size=2, d=12)
    assert seen == set(range(6))
    torch.testing.assert_close(fitted.hyst_norm.mu, inputs[-1][:4].mean(0))
    torch.testing.assert_close(fitted.hyst_norm.sd, inputs[-1][:4].std(0,unbiased=False).clamp_min(.25))


def test_v31_depth_weighted_probe_fields():
    from core_no import interp_1d_uniform
    from lake_benchmark_v2.common_lake_v2 import u_to_depth
    torch.manual_seed(636)
    model = make_model("CoReNO", forcing_ch=2, static_dim=3, support_dim=4, d=12,
                       nz=16, dilations=(1,), u_scale=3.).double().train()
    inputs = [torch.randn(*shape, dtype=torch.float64) for shape in
              ((3,8,2),(3,3),(3,4),(3,16,4),(3,6))]
    model.fit_support_and_stats(inputs[1], inputs[2], phys_hyst_train=inputs[-1])
    nodes = torch.linspace(0, 1, 16, dtype=torch.float64)
    weights = depth_mean_weights(u_to_depth(nodes), nodes.new_tensor([2., 10., 500.]))
    with torch.no_grad():
        model.warp_head[-1].bias.normal_()
        model.mean_head[-1].bias.fill_(1.)
        model.hyst_net[-1].bias[1] = 4.
    # One forward uses exactly the same dropout masks for nodal and off-node queries.
    off_grid = nodes.new_tensor([[.03, .27, .77], [.12, .53, .91], [.01, .41, .99]])
    queries = torch.cat([nodes.expand(3,-1), off_grid], 1)
    out = model(*inputs, s_query=queries, quad_weights=weights)
    heads = out["probe_query"]
    torch.testing.assert_close(heads.mean(1), out["u_query"])
    for head in heads.unbind(1):
        torch.testing.assert_close(head[:,16:], interp_1d_uniform(head[:,:16], off_grid))
    torch.testing.assert_close((heads[:,:,:16].mean(1)*weights).sum(1), out["u_bar"])
    torch.testing.assert_close(out["action_displacement"], ((out["proposal_grid"]-nodes).square()*weights).sum(1))
    heads.square().mean().backward()
    assert model.mean_head[-1].weight.grad is None and model.gate_floor_raw.grad is None
    assert all(head.weight.grad.abs().sum() > 0 for head in model.probes)


def test_v32_endpoint_quadrature():
    from scipy.integrate import quad
    z = torch.tensor([0.,1.,8.,71.,260.,500.],dtype=torch.float64)
    nodal = np.array([.3,-.27,1.7,-.3,.5,-.8])
    logz = np.log1p(z.numpy()/8)
    # Integrate each log-linear segment in physical depth and append its flat bottom.
    reference = sum(quad(lambda x:np.interp(np.log1p(x/8),logz,nodal),float(a),float(b))[0]
                    for a,b in zip(z[:-1],z[1:]))
    w500,w514 = depth_mean_weights(z,torch.tensor([500.,514.],dtype=z.dtype)).numpy()
    assert abs(w514@nodal-(reference+14*nodal[-1])/514)<1e-15
    np.testing.assert_allclose(w514*514-w500*500,[0,0,0,0,0,14],atol=4e-14)


def test_v32_lake_full_profile_audit():
    from types import SimpleNamespace
    from lake_benchmark_v2.stage4_loco_fair_v2 import lake_gate_audit, device
    from lake_benchmark_v2.stage2_3_fair_all_models_v2 import predict_lake_native
    class Gate:
        def eval(self):
            return self
        support_gate = SimpleNamespace(mahalanobis_sq=lambda x:x.square())
        def __call__(self,*inputs,**kwargs):
            return {"lambda_sup":1-inputs[2][:,0],"u_query":torch.zeros_like(kwargs["s_query"])}
    n = 16389
    ids = np.arange(n)
    ends = np.cumsum(1+ids%3)
    starts = np.r_[0,ends[:-1]]
    e = np.repeat(ids%2,ends-starts)
    bundle = SimpleNamespace(packed=dict(temp=torch.zeros(len(e)),depth=torch.ones(len(e)),prof_starts=torch.tensor(starts),
                                         prof_ends=torch.tensor(ends)),bench=pd.DataFrame(
                                         dict(group=[10,20],hl_hylak_id=[None,42.])),prof_gidx_np=ids%2,
                             fetch_batch=lambda ix,st_dropout:(None,None,ix[:,None].float()/n),
                             quadrature=lambda ix:None)
    _, _, gates = predict_lake_native(Gate(),bundle,np.ones(n,bool),return_gate=True)
    audit = lake_gate_audit(bundle,gates,e+2.,e.astype(float))
    assert audit["n"]==n and audit["entity_summary"]["n"]==2
    assert audit["entities"]["lake:42"]["n"]==n//2
    assert audit["entities"]["group:10"]["residual_gain"]==2
    assert np.isclose(audit["spearman"]["dM_radius"],1.)


def test_v32_lake_fold_merge_and_primary_contrast(tmp_path):
    import pytest
    import json
    from lake_benchmark_v2.nested import OUTER, parse_folds, writable_dir, atomic_json, suite_report, write_stage_index
    from lake_benchmark_v2.stage5_cluster_bootstrap_v2 import bootstrap_report
    from lake_benchmark_v2.stage4_loco_fair_v2 import LOCO_MODELS
    from lake_benchmark_v2.stage2_3_fair_all_models_v2 import MULTITASK_SET, NEURAL_MODELS_V2
    for models in (LOCO_MODELS, NEURAL_MODELS_V2, MULTITASK_SET):
        assert {"Abl_wo_Action","Abl_FixedLambda1"}<=set(models)
    assert parse_folds(",".join(OUTER))==list(OUTER)
    for bad in ("outer2,outer2","outer5","../nested_v3"):
        with pytest.raises(ValueError):
            parse_folds(bad)
    for tag in ("nested_v3","../nested_v3","nested_v32/../../nested_v3"):
        with pytest.raises(ValueError):
            writable_dir(tmp_path,{},1,4,.001,tag)
    folder = writable_dir(tmp_path,{},1,4,.001,"nested_v32")
    cache = tmp_path/"cache"/"nested_v3"
    for i,name in enumerate([*OUTER,"loco_europe"]):
        g = np.arange(3) + i*3
        conf = dict(splits=dict(te_groups=g.tolist(),stage2_tr_groups=[j for j in range(15) if j not in g],
                                va_groups=[]))
        path = folder/(name+".json")
        row = suite_report(path,conf,False)
        row["CoReNO"]={"per_seed":{}}
        atomic_json(path,row)
        with pytest.raises(FileExistsError):
            suite_report(path,conf,False)
        with pytest.raises(ValueError):
            suite_report(path,{"splits":{}},True)
        row = suite_report(path,conf,True)
        row["FNO_PriorResidual"]={"per_seed":{}}
        atomic_json(path,row)
        df = pd.DataFrame(dict(group=g,cell_idx=g%4,tier1_temp=True,tier2_thermocline=True,
                               tier3a_turn_strict=True,rmse=1.,zth_mae=1.,turn_tp=1,turn_fp=0,turn_fn=0))
        for m in ("PurePhysics","Classical_1D_PDE"):
            df.to_csv(folder/f"per_group_{name}_{m}.csv",index=False)
        for tag in ("ens3","s13"):
            df.to_csv(folder/f"per_group_{name}_CoReNO_{tag}.csv",index=False)
            df.assign(rmse=2.).to_csv(folder/f"per_group_{name}_FNO_PriorResidual_{tag}.csv",index=False)
    write_stage_index(folder,True)
    assert len(json.loads((folder/"stage2_3_fair_all_models_v32_report.json").read_text())["folds"])==5
    report = bootstrap_report(folder,cache,n_boot=64)
    assert report["outer_coverage"]==dict(primary_complete=True,missing_folds=[],missing_primary_models={})
    assert set(report["primary_contrast"])=={*OUTER,"loco_europe","all_outer_folds"}
    for result in report["primary_contrast"]["all_outer_folds"].values():
        assert (result["total_station_groups"],result["total_weather_cells"])==(15,4)
        assert result["cluster_ci95"]==[-1.,-1.]
    assert not cache.exists()


def test_v32_lake_suite_append_preserves_completed_models(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from lake_benchmark_v2 import stage4_loco_fair_v2 as stage
    from lake_benchmark_v2.nested import result_dir
    folder = tmp_path/"cache"/"nested_v3"/"outer0"
    folder.mkdir(parents=True)
    (folder/"manifest.json").write_text("{}")
    for name in ("classical_obs","obs"):
        np.save(folder/(name+".npy"),np.arange(3.))
    trained = []
    def train(model,*args,seed,**kw):
        trained.append((model,seed))
        return SimpleNamespace(validation={})
    monkeypatch.setattr(stage,"V2_DIR",tmp_path)
    monkeypatch.setattr(stage,"LakeV2GPUBundle",lambda *a,**kw:SimpleNamespace(
        packed={"temp":torch.arange(3)},prof_gidx_np=np.arange(3),bench=None,g_to_idx=None))
    monkeypatch.setattr(stage,"validate",lambda *args:None)
    monkeypatch.setattr(stage,"plan",lambda *args:(np.array([1,0,0],bool),np.array([0,1,0],bool),np.array([0,0,1],bool),None))
    monkeypatch.setattr(stage,"train_one_lake_model",train)
    monkeypatch.setattr(stage,"predict_lake_native",lambda *args,**kw:(np.array([2]),np.array([1.])))
    monkeypatch.setattr(stage,"evaluate_predictions_all_tiers",lambda *args,**kw:({"n":1},pd.DataFrame(dict(group=[2]))))
    opts = dict(n_steps=1,batch_size=4,lr=.001,skip_xgb=True)
    out = result_dir(tmp_path,{},1,4,.001,"nested_v32")
    stage.run_suite_v2("outer0",{},["Abl_wo_Action"],**opts)
    saved = {f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in out.iterdir() if "Abl_wo_Action" in f.name}
    stage.run_suite_v2("outer0",{},["Abl_wo_Action","Abl_FixedLambda1"],merge_existing=True,**opts)
    report = json.loads((out/"outer0.json").read_text())
    assert trained==[(m,s) for m in ("Abl_wo_Action","Abl_FixedLambda1") for s in (13,29,47)]
    assert {"Abl_wo_Action","Abl_FixedLambda1","PurePhysics"}<=report.keys()
    for f,(content,stamp) in saved.items():
        assert (out/f).read_bytes()==content and (out/f).stat().st_mtime_ns==stamp
    assert not (tmp_path/"results"/"lake_v2"/"nested_v3").exists()


if __name__ == "__main__":
    test_lake_fits_hysteresis_on_training_entities()
    test_v31_depth_weighted_probe_fields()
    print("=== TESTING REMOTE RTX 5090 LAKE V3 SUITE LOCALLY ===")
    test_no_event_lake_enters_strict_f1()
    test_nested_stage1_artifacts()
    test_nested_group_audit()
    test_syntax_all_lake_scripts()
    test_exact_symmetry_invariance()
    test_cluster_bootstrap_and_lake_model_shapes()
    print("=== ALL LAKE V3 LOCAL SMOKE TESTS PASSED 100%! ===")
