"""GlobalLakeBench-13K v2 — Stage 5: 2.5-deg Weather-Cell Cluster Bootstrap (10,000 resamples)
+ Fair Single-Seed vs Single-Seed & 3-Seed vs 3-Seed Statistical Audit!

Fixes the naive lake-level independence violation in v5 by resampling independent 2.5-deg NCEP
weather grid cells (`cell_idx`, 402 clusters) alongside lake-level bootstrap for full transparency!
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
if (BIG_DIR / "libs").exists() and str(BIG_DIR / "libs") not in sys.path:
    sys.path.insert(0, str(BIG_DIR / "libs"))

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core_no import add_gate_arguments, gate_config
from lake_benchmark_v2.nested import result_dir, writable_dir, atomic_json, OUTER, LOCO
import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parents[1]


def cluster_paired_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric_col: str,
    cluster_col: str = "cell_idx",
    tier_col: str | None = None,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict:
    """Cluster-level paired bootstrap resampling entire 2.5-deg meteorological grid cells."""
    cols_a = ["group",metric_col,cluster_col] + ([tier_col] if tier_col else [])
    assert set(df_a.group)==set(df_b.group)
    m = df_a[cols_a].merge(df_b[["group",metric_col]], on="group",suffixes=("_a","_b"), validate="one_to_one")
    if tier_col:
        m = m[m[tier_col].astype(bool)]
    m = m.dropna(subset=[f"{metric_col}_a", f"{metric_col}_b"])
    if len(m) == 0:
        return {"n_lakes": 0, "n_clusters": 0}

    m = m.copy()
    m["diff"] = m[f"{metric_col}_a"].astype(np.float64) - m[f"{metric_col}_b"].astype(np.float64)
    obs_delta = float(m["diff"].mean())

    # Aggregate cluster sums & counts so weighted cluster bootstrap yields exact cluster-level CI!
    assert m[cluster_col].notna().all()
    c_col = cluster_col
    grp = m.groupby(c_col)["diff"].agg(["sum", "count"])
    c_sums = grp["sum"].to_numpy(dtype=np.float64)
    c_cnts = grp["count"].to_numpy(dtype=np.float64)
    C = len(c_sums)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for k in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - k)
        idx = rng.integers(0, C, size=(sz, C))
        boot_means[k:k + sz] = c_sums[idx].sum(axis=1) / np.maximum(c_cnts[idx].sum(axis=1), 1.0)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Also compute lake-level bootstrap CI for transparent comparison with prior v5
    diffs_np = m["diff"].to_numpy(dtype=np.float64)
    n_l = len(diffs_np)
    rng_l = np.random.default_rng(seed + 1)
    lake_boot = np.empty(n_boot, dtype=np.float64)
    for k in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - k)
        idx_l = rng_l.integers(0, n_l, size=(sz, n_l))
        lake_boot[k:k + sz] = diffs_np[idx_l].mean(axis=1)
    l_lo, l_hi = np.percentile(lake_boot, [2.5, 97.5])
    return {
        "n_lakes": int(len(m)),
        "n_clusters": int(C),
        "mean_A": round(float(m[f"{metric_col}_a"].mean()), 4),
        "mean_B": round(float(m[f"{metric_col}_b"].mean()), 4),
        "delta": round(obs_delta, 4),
        "cluster_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "sig_win": bool(hi<0), "sig_loss": bool(lo>0),
        "lake_ci95": [round(float(l_lo), 4), round(float(l_hi), 4)],
        "lake_win_pct": round(100.0 * float((m["diff"] < 0).mean()), 2),

    }


def cluster_turnover(a,b,n_boot=10000,seed=2026,all_lakes=False):
    counts = ["turn_tp","turn_fp","turn_fn"]
    tier = "tier3a_turn_strict"
    assert set(a.group)==set(b.group)
    matched = a[["group","cell_idx",tier,*counts]].merge(b[["group",*counts]],on="group",
                                                        suffixes=("_a","_b"),validate="one_to_one")
    if not all_lakes:
        matched = matched[matched[tier].astype(bool)]
    assert matched["cell_idx"].notna().all()
    columns = [c+suffix for suffix in ("_a","_b") for c in counts]
    cells = matched.groupby("cell_idx")[columns].sum().to_numpy()
    result = dict(n_lakes=len(matched),n_clusters=len(cells))
    def f1(x):
        tp,fp,fn = x.T
        den = 2*tp+fp+fn
        return np.divide(2.*tp,den,out=np.full(den.shape,np.nan),where=den>0)
    totals = cells.sum(0)
    result["counts_A"],result["counts_B"] = totals[:3].tolist(), totals[3:].tolist()
    if not len(cells):
        return dict(**result,F1_A=None,F1_B=None,F1_ci95_A=None,F1_ci95_B=None,delta=None,cluster_ci95=None,valid_paired_draws=0,sig_win=False,sig_loss=False)
    rng = np.random.default_rng(seed)
    boot = np.concatenate([cells[rng.integers(len(cells),size=(min(256,n_boot-k),len(cells)))].sum(1)
                           for k in range(0,n_boot,256)])
    values = [f1(boot[:,:3]), f1(boot[:,3:])]
    values.append(values[0]-values[1])
    def ci(x):
        valid = x[np.isfinite(x)]
        return np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None
    ca,cb,delta = map(ci,values)
    fa,fb = f1(totals[None,:3])[0],f1(totals[None,3:])[0]
    return dict(**result,F1_A=float(fa) if np.isfinite(fa) else None,F1_B=float(fb) if np.isfinite(fb) else None,
                F1_ci95_A=ca,F1_ci95_B=cb,delta=float(fa-fb) if np.isfinite(fa-fb) else None,
                cluster_ci95=delta,valid_paired_draws=int(np.isfinite(values[-1]).sum()),
                sig_win=bool(delta and delta[0]>0),sig_loss=bool(delta and delta[1]<0))


def bootstrap_report(folder, cache, n_boot=10000):
    suites = [s for s in (*OUTER,*LOCO) if (folder/(s+".json")).is_file()]
    if not suites:
        raise FileNotFoundError(f"No suite reports in {folder}")
    sample_rep = json.loads((folder/(suites[0]+".json")).read_text())
    anchor_primary = "SH_FNO" if "SH_FNO" in sample_rep else "CoReNO"
    out = dict(
        primary=f"{anchor_primary} - FNO_PriorResidual, Tier-1 macro RMSE",
        anchor_primary=anchor_primary,
        primary_contrast={},
        primary_contrast_SH_Transolver={},
        interval="paired weather-cell percentile 95%",
        n_resamples=n_boot,
        suites={},
        suites_vs_SH_Transolver={},
    )
    expected_groups = set()
    fold_settings = {}
    missing = [s for s in OUTER if s not in suites]
    out["outer_coverage"] = dict(missing_folds=missing, missing_primary_models={})
    def tables(suite,tag):
        report = json.loads((folder/(suite+".json")).read_text())
        split = report["splits"]
        expected = set(split["te_groups"])
        if suite in OUTER:
            expected_groups.update(expected.union(split["va_groups"],split["stage2_tr_groups"]))
            fold_settings[suite] = {k:report.get(k) for k in ("version","gate","seeds","n_steps","batch_size","lr","deduplicate_depths")}
            absent = [m for m in (anchor_primary,"FNO_PriorResidual") if m not in report]
            if absent:
                out["outer_coverage"]["missing_primary_models"][suite] = absent
        mapping = {}
        for model,values in report.items():
            if isinstance(values,dict) and "per_seed" in values:
                mapping[model] = pd.read_csv(folder/f"per_group_{suite}_{model}_{tag}.csv")
        for model in ("PurePhysics","Classical_1D_PDE"):
            f = folder/f"per_group_{suite}_{model}.csv"
            if not f.is_file():
                f = cache/suite/(model+".csv")
            mapping[model] = pd.read_csv(f)
        for frame in mapping.values():
            if frame.group.duplicated().any() or set(frame.group)!=expected:
                raise ValueError(f"Missing or duplicate test groups in {suite}")
        return mapping

    def _compare_anchor(anchor, tabs):
        a = tabs[anchor]
        return {m:dict(tier1_rmse=cluster_paired_bootstrap(a,b,"rmse",tier_col="tier1_temp",n_boot=n_boot),
                       all_rmse=cluster_paired_bootstrap(a,b,"rmse",n_boot=n_boot),
                       tier2_zth=cluster_paired_bootstrap(a,b,"zth_mae",tier_col="tier2_thermocline",n_boot=n_boot),
                       tier3a_turnover=cluster_turnover(a,b,n_boot=n_boot),
                       all_lake_strict_turnover=cluster_turnover(a,b,all_lakes=True,n_boot=n_boot))
                for m,b in tabs.items() if m!=anchor}

    def record(suite,tag,tabs):
        if anchor_primary in tabs:
            a = tabs[anchor_primary]
            comparisons = _compare_anchor(anchor_primary, tabs)
            out["suites"].setdefault(suite,{})[tag] = comparisons
            if "FNO_PriorResidual" in comparisons:
                out["primary_contrast"].setdefault(suite,{})[tag] = dict(
                    total_station_groups=len(a),total_weather_cells=int(a.cell_idx.nunique()),
                    **comparisons["FNO_PriorResidual"]["tier1_rmse"])
        if "SH_Transolver" in tabs:
            at = tabs["SH_Transolver"]
            comp_t = _compare_anchor("SH_Transolver", tabs)
            out["suites_vs_SH_Transolver"].setdefault(suite,{})[tag] = comp_t
            if "Transolver_PriorResidual" in comp_t:
                out["primary_contrast_SH_Transolver"].setdefault(suite,{})[tag] = dict(
                    total_station_groups=len(at),total_weather_cells=int(at.cell_idx.nunique()),
                    vs_Transolver_PR=comp_t["Transolver_PriorResidual"]["tier1_rmse"],
                    vs_FNO_PR=comp_t["FNO_PriorResidual"]["tier1_rmse"] if "FNO_PriorResidual" in comp_t else None,
                )

    for tag in ("s13","ens3"):
        grouped = {s:tables(s,tag) for s in suites}
        for suite,tabs in grouped.items():
            record(suite, tag, tabs)
        if all(s in grouped for s in OUTER):
            folds = [grouped[s] for s in OUTER]
            if any(v!=fold_settings[OUTER[0]] for v in fold_settings.values()):
                raise ValueError("Cannot stack outer folds with different experimental settings")
            stacked = {m:pd.concat([f[m] for f in folds],ignore_index=True) for m in set.intersection(*map(set,folds))}
            groups = stacked["PurePhysics"].group
            if groups.duplicated().any() or set(groups)!=expected_groups:
                raise ValueError("Five outer holdouts do not partition the station groups")
            record("all_outer_folds",tag,stacked)
    out["outer_coverage"]["primary_complete"] = "all_outer_folds" in out["primary_contrast"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity_grouped",action="store_true",default=True)
    parser.add_argument("--n_steps",type=int,default=5000)
    parser.add_argument("--batch_size",type=int,default=2048)
    parser.add_argument("--lr",type=float,default=.002)
    parser.add_argument("--out_tag",help="Input result tag. Auto-detects nested_v32 then nested_v3")
    add_gate_arguments(parser)
    args = parser.parse_args()
    gate = gate_config(args)
    settings = (V2_DIR,gate,args.n_steps,args.batch_size,args.lr)
    tag = args.out_tag
    if tag is None:
        candidate = result_dir(*settings,"nested_v32")
        tag = "nested_v32" if any((candidate/(s+".json")).is_file() for s in (*OUTER,*LOCO)) else "nested_v3"
    folder = result_dir(*settings,tag)
    out = bootstrap_report(folder,V2_DIR/"cache"/"nested_v3")
    out.update(gate=gate,input_tag=tag)
    dest = writable_dir(*settings,"nested_v32" if tag=="nested_v3" else tag)
    if tag == "nested_v60":
        fname = "stage5_cluster_bootstrap_v60_report.json"
    elif tag == "nested_v50":
        fname = "stage5_cluster_bootstrap_v50_report.json"
    elif tag == "nested_v40":
        fname = "stage5_cluster_bootstrap_v40_report.json"
    elif tag == "nested_v33":
        fname = "stage5_cluster_bootstrap_v33_report.json"
    else:
        suffix = "_from_nested_v3" if tag=="nested_v3" else ""
        fname = f"stage5_cluster_bootstrap_v32{suffix}_report.json"
    atomic_json(dest/fname, out)


if __name__=="__main__":
    main()
