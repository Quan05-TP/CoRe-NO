"""Fresh-IC paired attribution on official PDEBench HDF5 trajectories."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.common_bench import extract_profile_regime_labels
from pdebench_official.run_pdebench_icml import causal_inputs, crossfit, project_field, thresholds
from run_local_icml_benchmarks import _to_flat_tensors, device, train_one_model, source_digests, digest
from run_local_v32_confirmatory import INPUTS, field_audit, predict, save_report, validate_report_path

MODELS = ("PurePhysics","CoReNO","CoReNO_CoarseInterp","FNO_PriorResidual","FNO_PriorResidual_FineGrid",
          "Localized_FNO_PriorResidual","APHYNITY_FullPrior","DeepONet_PriorResidual","Abl_StaticDistGate",
          "Abl_FixedLambda1","Abl_wo_Action","Abl_wo_Warp","Abl_wo_OrthoProj")
METRICS = ("space_time_rmse","per_step_rmse","nRMSE","moment_mae","cvar10_rmse")
ARCHIVE = ROOT/"results"/"official_pdebench_causal_v3_report.json"


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def archive_hashes(path, task):
    archived = json.loads(Path(path).read_text())["benchmarks"]
    key = {"diffsorp":"PDEBench_1D_DiffSorp", "burgers":"PDEBench_1D_Burgers_OOD_Nu"}[task]
    required = {"train","val","id","ood_init_tail" if task=="diffsorp" else "ood_nu"}
    if not required <= archived[key]["hash_audit"]["sha256"].keys():
        raise ValueError("Incomplete archive IC manifest")
    hashes = set()
    for row in archived.values():
        for values in row["hash_audit"]["sha256"].values():
            if not values or any(len(h)!=64 or any(c not in "0123456789abcdef" for c in h) for h in values):
                raise ValueError("Invalid archived IC hashes")
            hashes.update(values)
    return hashes


@dataclass
class IC:
    file: Path
    key: str | int
    coef: float
    initial: np.ndarray
    sha: str
    coarse_sha: str

    @property
    def identity(self):
        return f"{self.file.name}/{self.key}"


def catalogue(folder, task):
    rows, legacy = [], set()
    time = None
    coefficients = (1.,) if task=="diffsorp" else (.1,.01,.001)
    for nu in coefficients:
        file = folder/("1D_diff-sorp_NA_NA.h5" if task=="diffsorp" else f"1D_Burgers_Sols_Nu{nu}.hdf5")
        with h5py.File(file) as f:
            if task=="diffsorp":
                keys = sorted(k for k in f if k.isdigit())
                t = np.asarray(f[keys[0]]["grid"]["t"])
                initial = [np.asarray(f[k]["data"][0]).reshape(-1) for k in keys]
            else:
                data = f["tensor"]
                keys = range(len(data))
                t = np.asarray(f["t-coordinate"])[:data.shape[1]]
                initial = np.concatenate([data[i:i+128,0,:] for i in range(0,len(data),128)])
            if time is not None:
                np.testing.assert_array_equal(time,t)
            time = t
            for i,(key,ic) in enumerate(zip(keys,initial)):
                if ic.shape != (1024,):
                    raise ValueError(f"Expected 1024 native nodes in {file.name}")
                sha = fingerprint(ic)
                rows.append(IC(file,key,nu,ic,sha,fingerprint(project_field(ic,64,task))))
                # Superset of v3 source ranges, also covers duplicates across viscosities.
                if i < (1600 if task=="diffsorp" else 2400):
                    legacy.add(sha)
    return rows, time, legacy


def select_splits(rows, task, excluded, sizes, seed):
    """Allocate unique native AND projected ICs, using only time-zero covariates."""
    rng = np.random.default_rng(seed)
    used, used_coarse = set(excluded), set()
    pools = {nu:[r for r in rows if r.coef==nu and r.sha not in used] for nu in sorted({r.coef for r in rows})}
    for pool in pools.values():
        rng.shuffle(pool)

    def take(pool, count, predicate=lambda r:True):
        selected = []
        if count == 0:
            return selected
        for r in pool:
            if r.sha in used or r.coarse_sha in used_coarse or not predicate(r):
                continue
            selected.append(r)
            used.add(r.sha)
            used_coarse.add(r.coarse_sha)
            if len(selected)==count:
                return selected
        raise ValueError(f"Insufficient unique eligible ICs for {count} systems")

    train,val,test = sizes
    if min(sizes)<=0:
        raise ValueError("Split sizes must be positive")
    if task=="burgers":
        def balanced(n):
            return take(pools[.1], (n+1)//2) + take(pools[.01], n//2)
        groups = dict(train=balanced(train),val=balanced(val),id=balanced(test),ood_nu=take(pools[.001],test))
    else:
        pool = pools[1.]
        # Independent design pool defines the shift from IC covariates alone.
        design_n = max(8, len(pool)//10)
        lo,hi = np.quantile([r.initial.mean() for r in pool[:design_n]], [.15,.85])
        pool = pool[design_n:]
        center = lambda r: lo<=r.initial.mean()<=hi
        groups = dict(train=take(pool,train,center), val=take(pool,val,center), id=take(pool,test,center),
                      ood_init_tail=take(pool,test,lambda r:not center(r)))
    hashes = [r.sha for group in groups.values() for r in group]
    projected = [r.coarse_sha for group in groups.values() for r in group]
    if set(hashes)&excluded or len(set(hashes))!=len(hashes) or len(set(projected))!=len(projected):
        raise ValueError("IC overlap in frozen split manifest")
    return groups


def time_indices(task, t):
    if task=="burgers":
        times = np.arange(20,min(201,len(t)),12)
        if not len(times):
            times = np.arange(1,len(t))
        return times, times
    early, late = np.arange(8,min(65,len(t)),4), np.arange(68,min(101,len(t)),4)
    if not len(late):
        early, late = np.array_split(np.arange(1,len(t)),2)
    if not len(early) or not len(late):
        raise ValueError("DiffSorp requires two nonempty disjoint forecast horizons")
    return early, late


def read_labels(rows, task, times, held):
    """Read projected development labels and independent native held-out frames."""
    coarse, native = [], []
    with ExitStack() as stack:
        files = {p:stack.enter_context(h5py.File(p)) for p in {r.file for r in rows}}
        for r in rows:
            f = files[r.file]
            raw = np.asarray(f[r.key]["data"] if task=="diffsorp" else f["tensor"][r.key]).reshape(-1,1024)
            coarse.append(project_field(raw,64,task))
            if held:
                native.append(raw[times].copy())
    return np.stack(coarse), np.stack(native) if held else None


def pack_inputs(task, native_ic, t, ti, coef, cfg, mode):
    ic = project_field(native_ic,64,task) if mode=="coarse64" else native_ic
    return causal_inputs(task,ic,t,ti,coef,cfg,64,coarse_ic=mode=="coarse64")


def tamper(task, rows, t, ti, cfg, mode):
    row = rows[0]
    with h5py.File(row.file) as f:
        raw = np.asarray(f[row.key]["data"] if task=="diffsorp" else f["tensor"][row.key]).reshape(1,-1,1024)
    changed = raw.copy()
    changed[:,1:] = np.random.default_rng(885).normal(100,10,changed[:,1:].shape)
    assert not np.array_equal(project_field(raw[:,ti],64,task),project_field(changed[:,ti],64,task))
    features = [pack_inputs(task,x[:,0],t,ti,np.array([row.coef]),cfg,mode) for x in (raw,changed)]
    diffs = {k:float(np.abs(features[0][k]-features[1][k]).max()) for k in (*INPUTS,"u0")}
    if max(diffs.values())!=0:
        raise ValueError("Future-target tampering changed a forward input")
    return diffs


def trajectory_metrics(pred, truth, periodic_cells=False):
    err = pred.astype("f8")-truth
    step = np.sqrt(np.mean(err**2,axis=-1))
    norm = np.sqrt(np.mean(truth.astype("f8")**2,axis=-1))
    relative = np.divide(step,norm,out=np.full_like(step,np.nan),where=norm>0)
    n = truth.shape[-1]
    weights = np.ones(n)
    if not periodic_cells:
        weights[[0,-1]] = .5
    moment = np.abs(err @ (weights/weights.sum())).mean(1)
    rms = np.sqrt(np.mean(step**2,1))
    k = max(1,int(np.ceil(.1*len(rms))))
    cutoff = np.partition(rms,len(rms)-k)[-k]
    # Allocate ties fractionally so the per-IC contributions average to cohort CVaR.
    weights = (rms>cutoff).astype(float)
    tied = rms==cutoff
    weights[tied] = (k-weights.sum())/tied.sum()
    rows = (rms,step.mean(1),relative.mean(1),moment,rms*weights*len(rms)/k)
    per = {key:[float(v) if np.isfinite(v) else None for v in x] for key,x in zip(METRICS,rows)}
    summary = {key:float(x.mean()) if np.isfinite(x).all() else None for key,x in zip(METRICS,rows)}
    time_k = max(1,int(np.ceil(.1*step.shape[1])))
    per["time_cvar10_rmse"] = np.sort(step,axis=1)[:,-time_k:].mean(1).tolist()
    return dict(per_trajectory=per, summary=summary, zero_norm_frames=int((norm==0).sum()))


def paired_ci(a,b,n_boot=10000,seed=2026):
    x,y = [np.array([r["per_trajectory"][k] for k in METRICS],dtype=np.float64).T for r in (a,b)]
    n = len(x)
    tail = max(1,int(np.ceil(.1*n)))
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0,n_boot,256):
        idx = rng.integers(n,size=(min(256,n_boot-start),n))
        left,right = x[idx],y[idx]
        delta = (left-right).mean(1)
        def cvar(z):
            return np.partition(z[:,:,0],n-tail,axis=1)[:,-tail:].mean(1)
        delta[:,-1] = cvar(left)-cvar(right)
        draws.append(delta)
    draws = np.concatenate(draws)
    results = {}
    for j,k in enumerate(METRICS):
        left,right = a["summary"][k],b["summary"][k]
        if left is None or right is None:
            results[k] = dict(delta=None,ci95=None)
        else:
            results[k] = dict(delta=left-right,ci95=np.percentile(draws[:,j],[2.5,97.5]).tolist())
    return results


def run_mode(task, groups, t, times, labels, mode, models, seeds, steps, batch, n_boot):
    initial = {k:np.stack([r.initial for r in v]) for k,v in groups.items()}
    coefs = {k:np.array([r.coef for r in v]) for k,v in groups.items()}
    tr_ic = project_field(initial["train"],64,task) if mode=="coarse64" else initial["train"]
    tr = (tr_ic,labels["train"][0],coefs["train"],np.array([r.identity for r in groups["train"]]))
    fold,configs,full,manifest = crossfit(task,tr,t,times["train"],64,projected=mode=="coarse64")
    diff = tamper(task,groups["train"],t,times["train"],full,mode)
    samples,flat = {},{}
    for key in groups:
        ti = times[key]
        truth = labels[key][0][:,ti]
        def build(ix,cfg):
            return pack_inputs(task,initial[key][ix],t,ti,coefs[key][ix],cfg,mode)
        if key=="train":
            pieces = [build(fold==i,cfg) for i,cfg in enumerate(configs)]
            order = np.argsort(np.concatenate([np.flatnonzero(fold==i) for i in range(len(configs))]))
            inputs = {k:np.concatenate([p[k] for p in pieces])[order] for k in INPUTS}
        else:
            inputs = build(slice(None),full)
        samples[key] = truth
        data = dict(**inputs,u_true=truth,y_query=truth,mask=np.ones_like(truth),
                    s_query=np.broadcast_to(np.linspace(0,1,64,dtype="f4"),truth.shape),
                    **extract_profile_regime_labels(truth,*thresholds(task)))
        flat[key] = _to_flat_tensors(data,device)
    meta = dict(forcing_ch=2,static_dim=flat["train"]["static_inv"].shape[1],support_dim=6,phys_ch=4,hyst_dim=6,
                seq_len=8,dilations=(1,2,4),hyst_lags=(1,3,6),nz=64,ic_channel=True,projection_fp32=True,
                conserved_zero_moment=task=="burgers",u_scale=1.,u_shift=0.,M_mean=2.,M_shape=2.)
    report = dict(meta=meta,stage1_oof=manifest,full_prior=full,tamper_max_diff=max(diff.values()),
                  tamper_by_input=diff,models={},paired_ci95={})
    held = [key for key in groups if key not in ("train","val")]
    q = torch.arange(1024,device=device,dtype=torch.float32)/(1024 if task=="burgers" else 1023)
    families = {}
    for name in models:
        base = "CoReNO" if name=="CoReNO_CoarseInterp" else name
        if name=="FNO_PriorResidual" and "FNO_PriorResidual_FineGrid" in models:
            base = "FNO_PriorResidual_FineGrid"
        families.setdefault(base,[]).append(name)
    for base,variants in families.items():
        run_seeds = seeds[:1] if base=="PurePhysics" else seeds
        sums = {m:{k:[np.zeros_like(samples[k],dtype="f8"),np.zeros_like(labels[k][1],dtype="f8")] for k in held}
                for m in variants}
        for m in variants:
            report["models"][m] = dict(training_model=base,per_seed={},ensemble={},validation={},gate_reliability={})
        for seed in run_seeds:
            model = None if base=="PurePhysics" else train_one_model(base,meta,flat["train"],flat["val"],seed,steps,batch)
            for k in held:
                truth,native = samples[k],labels[k][1]
                coarse,gate = predict(model,flat[k],truth.shape)
                prior = flat[k]["phys_grid"][...,0].cpu().numpy().reshape(truth.shape)
                native_prior,_ = predict(None,flat[k],native.shape,coords=q)
                fine_ic = None
                if base=="FNO_PriorResidual_FineGrid" and mode=="native1024":
                    fine_ic = flat[k]["static_inv"][:,2:1026]
                for m in variants:
                    row = report["models"][m]
                    if base=="FNO_PriorResidual_FineGrid":
                        # Both decoders were identical on all 64 training nodes. Share the weights.
                        model.fine_grid = m=="FNO_PriorResidual_FineGrid"
                    if model is not None:
                        row["validation"][seed] = model.validation
                    fine,_ = predict(model,flat[k],native.shape,coords=q,coarse_interp_only=m=="CoReNO_CoarseInterp",
                                     fine_ic=fine_ic,batch=32)
                    scores = row["per_seed"].setdefault(seed,{}).setdefault(k,{})
                    for i,(res,p,y) in enumerate((("64",coarse,truth),("1024",fine,native))):
                        sums[m][k][i] += p
                        scores[res] = trajectory_metrics(p,y,task=="burgers" and i==1)
                        if gate is not None:
                            row["gate_reliability"].setdefault(seed,{}).setdefault(k,{})[res] = field_audit(
                                gate,(prior,native_prior)[i],p,y,[r.sha for r in groups[k]])
        for m in variants:
            for k in held:
                report["models"][m]["ensemble"][k] = {
                    res:trajectory_metrics(sums[m][k][i]/len(run_seeds),y,task=="burgers" and i==1)
                    for i,(res,y) in enumerate((("64",samples[k]),("1024",labels[k][1])))}
        print(task, mode, variants, "scored", flush=True)
    if "CoReNO" in models:
        for m in models:
            if m=="CoReNO":
                continue
            for tag in ["ensemble", *seeds]:
                def scores(name):
                    r = report["models"][name]
                    return r["ensemble"] if tag=="ensemble" else r["per_seed"][seeds[0] if name=="PurePhysics" else tag]
                a,b = scores("CoReNO"),scores(m)
                report["paired_ci95"].setdefault(m,{})[tag] = {
                    k:{res:paired_ci(a[k][res],b[k][res],n_boot) for res in ("64","1024")} for k in held}
    return report


def run_task(folder, task, *, archive=None, modes=("coarse64","native1024"), models=MODELS, seeds=(13,29,47),
             steps=1500,batch=256,sizes=(1200,240,200),split_seed=902026,n_boot=10000):
    if set(modes)-{"coarse64","native1024"} or set(models)-set(MODELS) or task not in ("diffsorp","burgers"):
        raise ValueError("Unknown mode, model, or PDE")
    rows,t,legacy = catalogue(folder,task)
    path = archive if archive is not None else ARCHIVE if ARCHIVE.is_file() else None
    excluded = archive_hashes(path,task) if path is not None else legacy
    groups = select_splits(rows,task,excluded,sizes,split_seed)
    unique_roles = {k:{r.sha for r in v} for k,v in groups.items()}
    intersections = {f"{a}__{b}":len(unique_roles[a] & unique_roles[b]) for a,b in combinations(unique_roles,2)}
    fresh = set.union(*(ids for k,ids in unique_roles.items() if k not in ("train","val")))
    archive_intersection = len(fresh & excluded)
    if archive_intersection or any(intersections.values()):
        raise ValueError("Frozen test ICs overlap another role or the archive")
    early,late = time_indices(task,t)
    times = {k:early for k in groups}
    if task=="diffsorp":
        for key,source in (("ood_time_extrap","id"),("ood_joint","ood_init_tail")):
            groups[key],times[key] = groups[source],late
    labels = {k:read_labels(v,task,times[k],k not in ("train","val")) for k,v in groups.items()}
    return dict(split_seed=split_seed, exclusion_source=str(path or "v3 source range superset"),
                n_excluded=len(excluded),archive_intersection=archive_intersection,role_intersections=intersections,
                paired_horizons=task=="diffsorp",time_indices={k:v.tolist() for k,v in times.items()},
                trajectory_ids={k:[r.identity for r in v] for k,v in groups.items()},
                sha256={k:[r.sha for r in v] for k,v in groups.items()},
                coarse_sha256={k:[r.coarse_sha for r in v] for k,v in groups.items()},
                modes={mode:run_mode(task,groups,t,times,labels,mode,models,seeds,steps,batch,n_boot) for mode in modes})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir",type=Path,required=True)
    p.add_argument("--exclude_v3_json",type=Path)
    p.add_argument("--ic_modes",default="coarse64,native1024")
    p.add_argument("--tasks",default="diffsorp,burgers")
    p.add_argument("--models",default=",".join(MODELS))
    p.add_argument("--seeds",default="13,29,47")
    p.add_argument("--n_steps",type=int,default=1500)
    p.add_argument("--batch_size",type=int,default=256)
    p.add_argument("--out_json",type=Path,default=ROOT/"results"/"official_pdebench_attribution_v32_report.json")
    a = p.parse_args()
    validate_report_path(a.out_json)
    seeds = list(map(int,a.seeds.split(",")))
    ver = "3.3" if "v33" in a.out_json.stem else "3.2"
    report = dict(version=ver,status="in_progress",seeds=seeds,n_steps=a.n_steps,batch_size=a.batch_size,
                  source_sha256={**source_digests(),Path(__file__).name:digest(__file__),
                                 "run_pdebench_icml.py":digest(Path(__file__).with_name("run_pdebench_icml.py")),
                                 "run_local_v32_confirmatory.py":digest(ROOT/"run_local_v32_confirmatory.py")},
                  n_resamples=10000,bootstrap_unit="paired IC",contrast="CoReNO minus comparator",
                  cvar10_definition="Worst ceil(0.1*N) trajectory RMS. Per-IC scaled contributions average to CVaR; ties share tail mass. Tail reselected on each draw.",
                  time_cvar10_definition="Within each trajectory, mean of the worst ceil(0.1*T) frame RMSEs.",
                  benchmarks={})
    for task in a.tasks.split(","):
        report["benchmarks"][task] = run_task(a.data_dir,task,archive=a.exclude_v3_json,modes=a.ic_modes.split(","),
                                               models=a.models.split(","),seeds=seeds,steps=a.n_steps,batch=a.batch_size)
        save_report(a.out_json,report)
    report["status"]="complete"
    save_report(a.out_json,report)


if __name__=="__main__":
    main()

