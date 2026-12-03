"""Causal initial-value prediction on official PDEBench files, with grouped OOF priors."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.common_bench import extract_profile_regime_labels, evaluate_pde_predictions, paired_bootstrap_systems
from core_no import add_gate_arguments, gate_config, DEFAULT_GATE
from run_local_icml_benchmarks import (ALL_MODELS, MULTITASK_MODELS, _to_flat_tensors, train_one_model,
                                       predict_split_dense, device, digest, source_digests)

MULTITASK_SET = MULTITASK_MODELS
PDEBENCH_MODELS = [m for m in ALL_MODELS if m != "CoReNO_v2_StaticGate"] + ["PatchTST","Mamba_MultiTask","PGNN_PhysLoss"]
def _extract_phys_features(u_phys_seq: np.ndarray, u_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Build domain-agnostic 4-ch physics grid [u_phys, du/ds, d2u/ds2, s] and 6-dim hysteresis summary."""
    # u_phys_seq: (N, T, nz)
    N, T, nz = u_phys_seq.shape
    ds = 1.0 / (nz - 1)
    du = np.gradient(u_phys_seq, ds, axis=-1) / (u_scale * 5.0)
    d2u = np.gradient(du, ds, axis=-1) / 5.0
    s_grid = np.broadcast_to(np.linspace(0.0, 1.0, nz, dtype=np.float32)[None, None, :], (N, T, nz))
    pg = np.stack([u_phys_seq, du.astype(np.float32), d2u.astype(np.float32), s_grid], axis=-1)  # (N, T, nz, 4)

    # 6-dim hysteretic summary from physics trajectory
    osc = (u_phys_seq.max(axis=-1) - u_phys_seq.min(axis=-1)) / u_scale
    mean_u = u_phys_seq.mean(axis=-1) / u_scale
    g_max = np.abs(du).max(axis=-1)
    s_front = np.argmax(np.abs(du), axis=-1).astype(np.float32) / (nz - 1)
    d_osc = np.zeros_like(osc)
    d_osc[:, 1:] = osc[:, 1:] - osc[:, :-1]
    osc_ema = np.zeros_like(osc)
    osc_ema[:, 0] = osc[:, 0]
    for k in range(1, T):
        osc_ema[:, k] = 0.85 * osc_ema[:, k - 1] + 0.15 * osc[:, k]
    ph = np.stack([osc, d_osc, osc_ema, mean_u, g_max, s_front], axis=-1).astype(np.float32)
    return pg, ph


def _solve_linear_burgers_prior(u0_batch: np.ndarray, t_grid: np.ndarray, nu_arr: np.ndarray, c_adv: float, nu_mult: float) -> np.ndarray:
    """Exact spectral solver for misspecified linearized advection-diffusion prior:
       du/dt + c_adv * u_bar * du/dx = (nu_mult * nu / pi) * d2u/dx2  on periodic [0, 1].
    Preserves EXACT 0-th moment conservation <u_phys, dx> == <u0, dx> identically for all t!
    """
    N, nz = u0_batch.shape
    T = len(t_grid)
    u0_hat = np.fft.rfft(u0_batch.astype(np.float64), axis=-1)   # (N, K)
    k_freq = 2.0 * np.pi * np.fft.rfftfreq(nz, d=1.0 / nz)        # (K,)
    u_bar = u0_batch.mean(axis=-1, keepdims=True).astype(np.float64)
    c_i = c_adv * u_bar[:, :, None]                               # (N, 1, 1)
    nu_eff = (nu_mult * nu_arr / np.pi)[:, None, None]            # (N, 1, 1)
    t_b = t_grid.astype(np.float64)[None, :, None]                # (1, T, 1)
    k_b = k_freq[None, None, :]                                   # (1, 1, K)
    # Exact Fourier multiplier exp((-nu_eff * k^2 - i * c_i * k) * t)
    mult = np.exp((-nu_eff * (k_b ** 2) - 1j * c_i * k_b) * t_b)
    u_hat = u0_hat[:, None, :] * mult
    return np.fft.irfft(u_hat, n=nz, axis=-1).astype(np.float32)


def project_field(field, nz, task):
    """Periodic Fourier projection with duplicate endpoint, or nodal linear interpolation."""
    if task == "burgers":
        n, m = field.shape[-1], nz-1
        spec = np.fft.rfft(field,axis=-1)
        keep = min(n,m)//2+1
        coeff = np.zeros((*field.shape[:-1],m//2+1),dtype=spec.dtype)
        coeff[...,:keep] = spec[...,:keep]
        if min(n,m)%2==0 and n!=m:
            coeff[...,keep-1] *= 2 if m<n else .5
        coarse = np.fft.irfft(coeff,n=m,axis=-1)*(m/n)
        return np.concatenate([coarse, coarse[..., :1]], axis=-1).astype("f4")
    pos = np.linspace(0, field.shape[-1]-1, nz)
    lo = np.minimum(pos.astype(int), field.shape[-1]-2)
    return (field[..., lo] + (pos-lo)*(field[..., lo+1]-field[..., lo])).astype("f4")


def solve_prior(task, u0, t, coef, cfg, nz, *, projected=False):
    initial = u0 if projected else project_field(u0, nz, task)
    if task == "burgers":
        u = _solve_linear_burgers_prior(initial[:, :-1], t-t[0], coef, *cfg)
        return np.concatenate([u, u[..., :1]], axis=-1)
    # Implicit Fickian prior with prescribed left concentration and approximate
    # reflecting right wall. No observed flux enters either boundary equation.
    u = initial.astype("f8")
    seq = [initial]
    factors = {}
    for dt in np.diff(t):
        if dt not in factors:
            r = cfg[0]*float(dt)*(nz-1)**2
            diag = np.full(nz,1+2*r)
            diag[0] = 1
            upper = np.full(nz-1,-r)
            upper[0] = 0
            lower = np.full(nz-1,-r)
            lower[-1] = -2*r
            for j in range(1,nz):
                lower[j-1] /= diag[j-1]
                diag[j] -= lower[j-1]*upper[j-1]
            factors[dt] = lower,diag,upper
        lower,diag,upper = factors[dt]
        u[:,0] = 1
        for j in range(1,nz):
            u[:,j] -= lower[j-1]*u[:,j-1]
        u[:,-1] /= diag[-1]
        for j in range(nz-2,-1,-1):
            u[:,j] = (u[:,j]-upper[j]*u[:,j+1])/diag[j]
        seq.append(u.astype("f4"))
    return np.stack(seq,axis=1)


def causal_inputs(task, u0, t, ti, coef, cfg, nz, support_include_time=False, *, coarse_ic=False):
    n, nt = len(u0), len(ti)
    def repeat(x):
        return np.broadcast_to(x[:,None,:], (n,nt,x.shape[1]))
    scalar = np.log10(coef) if task=="burgers" else np.ones(n)
    coords = np.broadcast_to(t[ti][None,:,None],(n,nt,1))
    scalar = repeat(scalar[:,None])
    exog = np.concatenate([coords, scalar],axis=-1).astype("f4")
    # All branch encoders receive every native IC sample and the physical query
    # time. Spectral decoders additionally lift the same prior-resolution IC.
    projected = u0 if coarse_ic else project_field(u0,nz,task)
    static = np.concatenate([exog, repeat(projected)] if coarse_ic else [exog, repeat(u0), repeat(projected)],axis=-1)
    summary = np.stack([u0.mean(1), u0.std(1), u0.min(1), u0.max(1),
                        np.abs(np.diff(u0,axis=1)).mean(1)],axis=1)
    support = np.concatenate([scalar, repeat(summary)],axis=-1)
    if support_include_time:
        support = np.concatenate([support,coords],axis=-1)
    pg, ph = _extract_phys_features(solve_prior(task,u0,t,coef,cfg,nz,projected=coarse_ic),1.0)
    return dict(u0=repeat(u0), static_inv=static.astype("f4"), support_vec=support.astype("f4"),
                forcing_seq=np.broadcast_to(exog[:,:,None,:],(n,nt,8,2)),
                phys_grid=pg[:,ti], phys_hyst=ph[:,ti])


def pack(task, trajectory, t, ti, coef, cfg, nz, include_time, seed, native_ic=None):
    u0 = trajectory[:,0] if native_ic is None else native_ic
    inputs = causal_inputs(task,u0,t,ti,coef,cfg,nz,include_time)
    # Targets and all auxiliary labels are constructed after the forward inputs.
    truth = project_field(trajectory[:,ti],nz,task) if native_ic is None else trajectory[:,ti]
    c,s = thresholds(task)
    return dict(**inputs, u_true=truth, **extract_profile_regime_labels(truth,c,s),
                s_query=np.broadcast_to(np.linspace(0,1,nz,dtype="f4"),truth.shape),
                y_query=truth, mask=np.ones_like(truth))


def tamper_test(task, trajectory, t, ti, coef, cfg, nz, include_time=False, native_ic=None):
    rng = np.random.default_rng(885)
    changed = trajectory.copy()
    changed[:,1:] = rng.normal(100,10,changed[:,1:].shape)
    before, after = [pack(task,y,t,ti,coef,cfg,nz,include_time,11,native_ic) for y in (trajectory,changed)]
    assert not np.array_equal(before["u_true"],after["u_true"])
    audit = {}
    for key in ("forcing_seq","static_inv","support_vec","u0","phys_grid","phys_hyst","s_query"):
        a,b = before[key],after[key]
        audit[key] = float(np.max(np.abs(a-b)))
        assert a.tobytes()==b.tobytes() and audit[key]==0, key
    return audit


def thresholds(task):
    return (0.35,0.8) if task=="burgers" else (0.45,0.70)


def hash_audit(by_split):
    hashes = {k:[hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
                 for row in v] for k,v in by_split.items()}
    intersections = {}
    for a,b in itertools.combinations(hashes,2):
        count = len(set(hashes[a]) & set(hashes[b]))
        intersections[a+"__"+b] = count
        assert count==0, (a,b,count)
    for k, values in hashes.items():
        assert len(set(values))==len(values), f"Duplicate initial field within {k}"
    return dict(sha256=hashes,intersection_sizes=intersections)


def crossfit(task, tr, t, ti, nz, folds=4, *, projected=False):
    u0,y,coef,ids = tr
    candidates = (list(itertools.product((0.5,0.8,1.0,1.2),(0.5,1,2,4,8)))
                  if task=="burgers" else [(v,) for v in np.geomspace(1e-5,2e-3,18)])
    # Candidate solvers have no data-dependent parameters until selection.
    # Cache independent trajectory losses, then select on each complement.
    scores = np.empty((len(u0),len(candidates)))
    for j,cfg in enumerate(candidates):
        for lo in range(0,len(u0),32):
            sl = slice(lo,lo+32)
            prior = solve_prior(task,u0[sl],t[:max(ti)+1],coef[sl],cfg,nz,projected=projected)
            scores[sl,j] = np.mean((prior[:,ti]-y[sl][:,ti])**2,axis=(1,2))
    fids = np.empty(len(u0),int)
    rng = np.random.default_rng(494)
    for v in np.unique(coef):
        group = rng.permutation(np.flatnonzero(coef==v))
        fids[group] = np.arange(len(group)) % folds
    rows, configs = [], []
    for k in range(folds):
        fits, held = fids!=k, fids==k
        assert held.any() and set(coef[fits])==set(coef)
        assert not set(ids[fits]) & set(ids[held])
        best = candidates[scores[fits].mean(0).argmin()]
        configs.append(best)
        rows.append(dict(fit_ids=ids[fits].tolist(), held_ids=ids[held].tolist(), config=best))
    return fids,configs,candidates[scores.mean(0).argmin()],rows


def load_burgers(data_dir,nz):
    splits = {}
    time_grid = None
    for name,lo,hi in (("train",0,600),("val",600,720),("id",720,920),("ood_nu",2000,2400)):
        rows = []
        for nu,offset in ([(0.001,0)] if name=="ood_nu" else [(0.1,0),(0.01,1000)]):
            with h5py.File(data_dir/f"1D_Burgers_Sols_Nu{nu}.hdf5","r") as f:
                data = f["tensor"]
                t = np.asarray(f["t-coordinate"])[:data.shape[1]]
                if time_grid is not None:
                    np.testing.assert_array_equal(t,time_grid)
                time_grid = t
                assert data.shape[0]>=hi+offset
                for i in range(lo+offset,hi+offset,16):
                    raw = data[i:min(i+16,hi+offset)]
                    rows.append((raw[:,0].copy(), project_field(raw,nz,"burgers"),
                                 np.full(len(raw),nu), np.arange(i,i+len(raw))))
        splits[name] = tuple(np.concatenate(v) for v in zip(*rows))
    ids = {k:v[0] for k,v in splits.items()}
    audit = hash_audit(ids)
    audit["projected_intersections"] = hash_audit({k:project_field(v,nz,"burgers") for k,v in ids.items()})["intersection_sizes"]
    times = np.arange(20,min(201,len(time_grid)),12)
    return splits,time_grid,{k:times for k in splits},audit


def load_diffsorp(data_dir,nz):
    fields,initial = [],[]
    with h5py.File(data_dir/"1D_diff-sorp_NA_NA.h5","r") as f:
        keys = sorted(k for k in f if k.isdigit())[:1600]
        if not keys: raise ValueError("DiffSorp file has no trajectory groups")
        t = np.asarray(f[keys[0]]["grid"]["t"])
        for key in keys:
            raw = np.asarray(f[key]["data"]).reshape(len(t),-1)
            initial.append(raw[0].copy())
            fields.append(project_field(raw,nz,"diffsorp"))
    initial,fields = np.stack(initial),np.stack(fields)
    mass = initial.mean(1)
    lo,hi = np.percentile(mass,[15,85])
    rng = np.random.default_rng(2026)
    center = rng.permutation(np.flatnonzero((mass>=lo)&(mass<=hi)))
    tail = rng.permutation(np.flatnonzero((mass<lo)|(mass>hi)))
    tr,va,held = np.split(center,[int(.65*len(center)),int(.80*len(center))])
    # Pair the same held-out ICs across horizons to isolate time effects.
    groups = dict(train=tr,val=va,id=held,ood_init_tail=tail,ood_time_extrap=held,ood_joint=tail)
    early,late = np.arange(8,65,4), np.arange(68,101,4)
    times = {k:(late if k in ("ood_joint","ood_time_extrap") else early) for k in groups}
    audit = hash_audit({k:initial[groups[k]] for k in ("train","val","id","ood_init_tail")})
    audit["paired_evaluation_ICs"] = [["id","ood_time_extrap"],["ood_init_tail","ood_joint"]]
    return {k:(initial[i],fields[i],np.ones(len(i)),np.array(keys)[i]) for k,i in groups.items()},t,times,audit


def native_targets(task, folder, split, times):
    """Read held-out target frames in the original cell order, independently of model inputs."""
    _, _, coefficients, ids = split
    if task == "diffsorp":
        with h5py.File(folder/"1D_diff-sorp_NA_NA.h5") as f:
            return np.stack([f[str(key)]["data"][times].reshape(len(times),-1) for key in ids])
    rows = [None]*len(ids)
    for nu in np.unique(coefficients):
        with h5py.File(folder/f"1D_Burgers_Sols_Nu{nu}.hdf5") as f:
            for i in np.flatnonzero(coefficients==nu):
                rows[i] = f["tensor"][int(ids[i]),times,:]
    return np.stack(rows)


@torch.no_grad()
def native_prediction(model, flat, shape, task):
    from core_no import interp_1d_uniform
    n = shape[-1]
    q = torch.arange(n,device=device,dtype=torch.float32)/(n if task=="burgers" else n-1)
    values = []
    for i in range(0,len(flat["phys_grid"]),128):
        args = [flat[k][i:i+128] for k in ("forcing_seq","static_inv","support_vec","phys_grid","phys_hyst")]
        coords = q.expand(len(args[0]),-1)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
            pred = (interp_1d_uniform(args[3][...,0],coords) if model is None
                    else model(*args,s_query=coords)["u_query"])
        values.append(pred.float().cpu().numpy())
    return np.concatenate(values).reshape(shape)


def native_metrics(pred, truth):
    e = np.sqrt(np.mean((pred.astype("f8")-truth)**2,axis=-1))
    norm = np.sqrt(np.mean(truth.astype("f8")**2,axis=-1))
    prefix = f"native_{truth.shape[-1]}_"
    return {prefix+"rmse":float(e.mean()), prefix+"nRMSE":float((e/norm).mean()) if np.all(norm>0) else None}


def run_task(task,data_dir,n_steps,batch_size,gate,include_time,field_only=False):
    start=time.perf_counter()
    nz = 64
    splits,t,times,audit = (load_burgers if task=="burgers" else load_diffsorp)(data_dir,nz)
    tr = splits["train"]
    fids,configs,full,fold_audit = crossfit(task,tr,t,times["train"],nz)
    samples = {}
    def build(name,ix,cfg):
        ic,y,coef,_ = splits[name]
        return pack(task,y[ix],t,times[name],coef[ix],cfg,nz,include_time,11,ic[ix])
    pieces = [build("train",fids==k,cfg) for k,cfg in enumerate(configs)]
    order = np.argsort(np.concatenate([np.flatnonzero(fids==k) for k in range(len(configs))]))
    samples["train"] = {key:np.concatenate([v[key] for v in pieces])[order] for key in pieces[0]}
    del pieces
    for name in splits:
        if name!="train":
            samples[name] = build(name,slice(None),full)
    tamper = tamper_test(task,tr[1][:4],t,times["train"],tr[2][:4],full,nz,include_time,tr[0][:4])
    st = samples["train"]
    meta = dict(forcing_ch=2, seq_len=8, dilations=(1,2,4), hyst_lags=(1,3,6),
                static_dim=st["static_inv"].shape[-1],support_dim=st["support_vec"].shape[-1],
                phys_ch=4,hyst_dim=6,nz=nz,ic_channel=True,projection_fp32=True,u_scale=1.,u_shift=0.,
                M_mean=2.,M_shape=2.,gate=gate,field_only=field_only,has_inversion_regime=False,conserved_zero_moment=(task=="burgers"))
    result = dict(meta=meta, hash_audit=audit, tamper_max_diff=tamper, stage1_oof=fold_audit,
                  full_train_prior=full, support_include_time=include_time, time_indices={k:v.tolist() for k,v in times.items()},
                  trajectory_ids={k:v[3].tolist() for k,v in splits.items()},models={},paired_rmse={})
    result["data_and_prior_seconds"] = time.perf_counter()-start
    flat = {k:_to_flat_tensors(v,device) for k,v in samples.items()}
    per_sys = {}
    eval_names = [k for k in samples if k not in ("train","val")]
    truth_native = {k:native_targets(task,data_dir,splits[k],times[k]) for k in eval_names}
    result["native_grid"] = dict(n=tr[0].shape[-1], training_nodes=nz, evaluation_only=True,
                                 coordinate="j/n periodic" if task=="burgers" else "j/(n-1) first-to-last sample")
    for model in dict.fromkeys(["PurePhysics",*PDEBENCH_MODELS]+(["ProbConserv_LearnedMean"] if task=="diffsorp" else [])):
        native_sum = {k:np.zeros_like(v,dtype="f8") for k,v in truth_native.items()}
        validations = {}
        train_seconds = infer_seconds = 0.
        metrics, predictions = {}, {k:[] for k in eval_names}
        for seed in ([13] if model=="PurePhysics" else [13,29,47]):
            if model!="PurePhysics":
                before=time.perf_counter()
                mdl = train_one_model(model,meta,flat["train"],flat["val"],seed,n_steps,batch_size)
                validations[str(seed)] = mdl.validation
                train_seconds += time.perf_counter()-before
            metrics[str(seed)] = {}
            for k in eval_names:
                truth = samples[k]["u_true"]
                before=time.perf_counter()
                p = (samples[k]["phys_grid"][...,0] if model=="PurePhysics"
                     else predict_split_dense(mdl,flat[k],truth.shape[:2]))
                native = native_prediction(None if model=="PurePhysics" else mdl,flat[k],truth_native[k].shape,task)
                native_sum[k] += native
                infer_seconds += time.perf_counter()-before
                metrics[str(seed)][k],_ = evaluate_pde_predictions(p,truth,*thresholds(task))
                metrics[str(seed)][k].update(native_metrics(native,truth_native[k]))
                predictions[k].append(p)
        ens = {}
        per_sys[model] = {}
        for k in eval_names:
            pred = np.mean(predictions[k],axis=0)
            ens[k],per_sys[model][k] = evaluate_pde_predictions(pred,samples[k]["u_true"],*thresholds(task),ci_resamples=10000)
            ens[k].update(native_metrics(native_sum[k]/len(metrics),truth_native[k]))
        result["models"][model] = dict(validation=validations,single_seed=metrics,ensemble=ens,training_seconds=train_seconds,
                                       inference_seconds=infer_seconds,parameters=0 if model=="PurePhysics" else sum(p.numel() for p in mdl.parameters()))
        print(task,model,{k:v["rmse"] for k,v in ens.items()},flush=True)
    for model,ps in per_sys.items():
        if model!="CoReNO":
            result["paired_rmse"][model] = {k:paired_bootstrap_systems(per_sys["CoReNO"][k],ps[k]) for k in eval_names}
    result["elapsed_sec"] = time.perf_counter()-start
    files = ([data_dir/f"1D_Burgers_Sols_Nu{nu}.hdf5" for nu in (.001,.01,.1)] if task=="burgers"
             else [data_dir/"1D_diff-sorp_NA_NA.h5"])
    result["input_sha256"] = {p.name:digest(p) for p in files}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",type=Path,default=Path("/root/autodl-tmp/core_no_pdebench/data"))
    parser.add_argument("--out_json",type=Path,default=ROOT/"results"/"official_pdebench_causal_v3_report.json")
    parser.add_argument("--tasks",default="diffsorp,burgers")
    parser.add_argument("--n_steps",type=int,default=1500)
    parser.add_argument("--batch_size",type=int,default=256)
    parser.add_argument("--support_include_time",action="store_true")
    parser.add_argument("--field_only",action="store_true",help="Omit auxiliary gradient/front/regime supervision for all models")
    add_gate_arguments(parser)
    args = parser.parse_args()
    gate = gate_config(args)
    if "v3" not in args.out_json.stem:
        raise ValueError("Use a fresh v3 output filename")
    start = time.perf_counter()
    report = dict(protocol="causal_forward_v3",source_sha256={**source_digests(),Path(__file__).name:digest(__file__)},
                  device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu",torch_version=torch.__version__,
                  cuda_version=torch.version.cuda,gate=gate,seeds=[13,29,47],steps=args.n_steps,
                  batch_size=args.batch_size,benchmarks={})
    names = dict(burgers="PDEBench_1D_Burgers_OOD_Nu",diffsorp="PDEBench_1D_DiffSorp")
    for task in args.tasks.split(","):
        report["benchmarks"][names[task]] = run_task(task,args.data_dir,args.n_steps,args.batch_size,gate,args.support_include_time,args.field_only)
        report["elapsed_sec"] = time.perf_counter()-start
        args.out_json.parent.mkdir(parents=True,exist_ok=True)
        tmp = args.out_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(json.loads(json.dumps(report),parse_constant=lambda _:None),indent=2,allow_nan=False))
        tmp.replace(args.out_json)


if __name__=="__main__":
    main()
