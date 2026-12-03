"""Assemble two disjoint model batches that used identical data, seeds and budgets."""
import json
import hashlib
import shutil
import sys
import tempfile
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.common_bench import paired_bootstrap_systems
from run_local_icml_benchmarks import ALL_MODELS, FULL_PRIOR_CONTROLS, source_digests

dst = ROOT/"results"/"local_3benchmarks_v3_report.json"
extra_file = ROOT/"results"/"local_3benchmarks_full_prior_v3_report.json"
base = json.loads(dst.read_text())
extra = json.loads(extra_file.read_text())
assert base["status"]==extra["status"]=="complete"
assert base["models"]==[m for m in ALL_MODELS if m not in FULL_PRIOR_CONTROLS]
assert extra["models"]==FULL_PRIOR_CONTROLS
assert all(base[k]==extra[k] for k in ("seeds","steps","device","batch_size","width","lr","gate","torch_version","cuda_version"))
equivalence = json.loads((ROOT/"cache/v3/extended_factory_equivalence.json").read_text())
assert equivalence["original_source_sha256"]==base["source_sha256"]
assert equivalence["extended_source_sha256"]==extra["source_sha256"]==source_digests()
assert set(equivalence["models"])==set(base["models"])
base_finish, extra_finish = dst.stat().st_mtime, extra_file.stat().st_mtime
assert base_finish-base["total_elapsed_sec"] < extra_finish-extra["total_elapsed_sec"] < extra_finish <= base_finish

for name, benchmark in base["benchmarks"].items():
    ext = extra["benchmarks"][name]
    assert ext["meta"]==benchmark["meta"]
    assert ext["models"]["PurePhysics"]==benchmark["models"]["PurePhysics"]
    original = benchmark["system_rmse"]["CoReNO"]
    for model in FULL_PRIOR_CONTROLS:
        assert model not in benchmark["models"]
        benchmark["models"][model] = ext["models"][model]
        systems = benchmark["system_rmse"][model] = ext["system_rmse"][model]
        for tag, estimator in (("ens3","ensemble"),("s13","single")):
            benchmark["bootstrap_vs_CoReNO_"+tag][model] = {
                split+"_rmse":paired_bootstrap_systems(original[split+"_"+estimator],systems[split+"_"+estimator])
                for split in ("id","ood")}
    benchmark["supplement_elapsed_min"] = ext["elapsed_min"]

# Hold the seed-ensemble definition fixed and jointly resample systems within
# each task. A simultaneous interval remains interpretable after ranking controls.
comparators = ["FNO_PriorResidual","DeepONet_PriorResidual","TCN_PriorResidual",
               "APHYNITY_Hybrid","ProbConserv_LearnedMean","Localized_FNO",*FULL_PRIOR_CONTROLS]
rng = np.random.default_rng(2026)
maximum = np.zeros(10000)
estimates = {}
for task, benchmark in base["benchmarks"].items():
    systems = benchmark["system_rmse"]
    ours = np.asarray(systems["CoReNO"]["ood_ensemble"])
    rival = np.stack([systems[k]["ood_ensemble"] for k in comparators],axis=1)
    difference = ours[:,None]-rival
    estimate = difference.mean(0)
    se = difference.std(0,ddof=1)/np.sqrt(len(ours))
    estimates[task] = estimate,se
    tail = int(np.ceil(len(ours)/10))
    resampled_tail = []
    for offset in range(0,10000,250):
        pick = rng.integers(len(ours),size=(250,len(ours)))
        bootstrap = difference[pick].mean(1)-estimate
        student = np.divide(bootstrap,se,where=se>0,out=np.zeros_like(bootstrap))
        maximum[offset:offset+250] = np.maximum(maximum[offset:offset+250],np.abs(student).max(1))
        a,b = np.sort(ours[pick],axis=1),np.sort(rival[pick],axis=1)
        resampled_tail.append(a[:,-tail:].mean(1)[:,None]-b[:,-tail:].mean(1))
    tail_ci = np.percentile(np.concatenate(resampled_tail),[2.5,97.5],axis=0)
    tail_delta = np.sort(ours)[-tail:].mean()-np.sort(rival,axis=0)[-tail:].mean(0)
    benchmark["ood_cvar10_paired_pointwise"] = {
        model:dict(delta=float(tail_delta[i]),ci95=tail_ci[:,i].tolist(),tail_systems=tail)
        for i,model in enumerate(comparators)}
critical = float(np.quantile(maximum,.95))
base["ood_simultaneous_inference"] = dict(family="three OOD tasks x nine named controls, ensemble system mean RMSE",
    critical_value=critical,n_resamples=10000,seed=2026,method="centered paired system bootstrap, fixed-SE max absolute t",
    intervals={task:{k:dict(delta=float(mean[i]),ci95=[float(mean[i]-critical*se[i]),float(mean[i]+critical*se[i])])
                     for i,k in enumerate(comparators)} for task,(mean,se) in estimates.items()})

base["execution_batches"] = [
    dict(models=batch["models"],source_sha256=batch["source_sha256"],elapsed_sec=batch["total_elapsed_sec"])
    for batch in (base,extra)]
base["source_sha256"] = extra["source_sha256"]
base["models"] = ALL_MODELS
base["timing_note"] = "The full-prior supplement ran wholly within the main batch wall-clock interval. Per-model times include test evaluation and may overlap across batches."
base["main_worker_runtime"] = json.loads((ROOT/"cache/v3/main_worker_runtime.json").read_text())
history = json.loads((Path(tempfile.gettempdir())/"coreno_history_sha256.json").read_text())
for name, digest in history.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
base["historical_archive_check"] = {"unchanged_files":len(history),
    "sha256":{Path(name).as_posix():digest for name,digest in history.items()}}
shutil.copyfile(dst,ROOT/"cache/v3/main_source/base19_v3_report.json")
tmp = dst.with_suffix(".tmp")
tmp.write_text(json.dumps(base,indent=2,allow_nan=False))
tmp.replace(dst)
print(len(ALL_MODELS),"neural models in each benchmark")
