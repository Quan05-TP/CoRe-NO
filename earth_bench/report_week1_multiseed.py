"""Multi-Seed Statistical Aggregator & Week-1 Kill-Switch Audit Report for S^2 SWE Benchmark.

Reads all `res_*.json` in a results directory, groups by model variant across seeds, computes
mean +- std, paired per-seed gains, end-to-end latency ratios vs unconstrained SFNO, conservation
drifts, dual teleportation suppression, and exports a clean Markdown summary ready for independent
read-only Codex audit.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def extract_metrics(d: dict) -> Dict[str, float]:
    ev = d["eval"]
    id_s = ev["id_grf"]["steps"]
    lg_s = ev["id_long_1460h"]["steps"]
    gal_s = ev["ood_galewsky"]["steps"]
    gw_s = ev["ood_gwave"]["steps"]
    galf_s = ev.get("ood_galewsky_family", {}).get("steps", {})
    gwf_s = ev.get("ood_gwave_family", {}).get("steps", {})
    tp = ev["teleportation"]
    prof = d["profile"]
    b_key = prof.get("b_large_key", "b16")
    return {
        "n_params": float(d["train_info"]["n_params"]),
        "train_sec": float(d["train_info"]["train_wall_sec"]),
        "val_score": float(d["train_info"]["best_val_score"]),
        "best_epoch": float(d["train_info"].get("best_epoch", float("nan"))),
        "id_1h": float(id_s["1h"]["rel_l2_mean"]),
        "id_10h": float(id_s["10h"]["rel_l2_mean"]),
        "id_24h": float(id_s["24h"]["rel_l2_mean"]),
        "id_120h": float(id_s["120h"]["rel_l2_mean"]),
        "id_120h_surv": float(id_s["120h"].get("surv_frac", 1.0 - ev["id_grf"]["fail_rate"])),
        "id_120h_spec": float(id_s["120h"]["spec_log10_rmse"]),
        "long_surv_h": float(ev["id_long_1460h"].get("mean_survival_hours", float("nan"))),
        "long_fail": float(ev["id_long_1460h"]["fail_rate"]),
        "long_360h": float(lg_s["360h"]["rel_l2_mean"]),
        "long_1460h_spec": float(lg_s["1460h"]["spec_log10_rmse"]),
        "gal_10h": float(gal_s["10h"]["rel_l2_mean"]),
        "gal_24h": float(gal_s["24h"]["rel_l2_mean"]),
        "gal_24h_tr30N": float(gal_s["24h"]["transport_30N_rel_err"]),
        "gal_24h_spec": float(gal_s["24h"]["spec_log10_rmse"]),
        "galf_24h": float(galf_s["24h"]["rel_l2_mean"]) if "24h" in galf_s else float("nan"),
        "gwf_24h": float(gwf_s["24h"]["rel_l2_mean"]) if "24h" in gwf_s else float("nan"),
        "gw_6h": float(gw_s["6h"]["rel_l2_mean"]),
        "gw_24h": float(gw_s["24h"]["rel_l2_mean"]),
        "tr30N_24h": float(id_s["24h"]["transport_30N_rel_err"]),
        "tr30N_24h_bias": float(id_s["24h"].get("transport_30N_signed_bias", float("nan"))),
        "mass_phi_120h": float(id_s["120h"]["rel_mass_phi_drift"]),
        "mech90_rms": float(tp["mech_far90_rms_m2s2"]),
        "compact90_rms": float(tp.get("compact_far90_wrms_m2s2", float("nan"))),
        "ic90_1h": float(tp["excess_far90_rms_1h"]),
        "b1_inf_ms": float(prof["b1"].get("fwd_inf_p50_ms", prof["b1"]["fwd_p50_ms"])),
        "b1_fwd_ms": float(prof["b1"]["fwd_p50_ms"]),
        "b16_fwd_ms": float(prof[b_key]["fwd_p50_ms"]),
        "b16_bwd_ms": float(prof[b_key]["bwd_p50_ms"]),
        "b16_vram_mb": float(prof[b_key]["peak_vram_mb"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, required=True)
    p.add_argument("--out-md", type=str, default="")
    args = p.parse_args()

    rdir = Path(args.results_dir)
    by_model: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    for f in sorted(rdir.glob("res_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        name = d["mode"] + (f"_{d['tag']}" if d.get("tag") else "")
        by_model[name][int(d["seed"])] = extract_metrics(d)

    order = [
        "unconstrained", "mean_fix", "probconserv", "direct_fv_fct",
        "fluxgnn", "transolver", "v61_hdiv_conv350", "v61_hdiv_fp64",
        "lsfc_fixed_a10", "lsfc_learned_a10",
        "lsfc_fixed", "lsfc_learned",
    ]
    models = [m for m in order if m in by_model] + [m for m in sorted(by_model) if m not in order]
    base_b16 = np.mean([v["b16_fwd_ms"] for v in by_model["unconstrained"].values()]) if "unconstrained" in by_model else 1.0

    lines: List[str] = []
    lines.append("# S^2 SWE Multi-Seed Audit Report (`legendre-gauss`, 1h cadence)\n")
    lines.append("| Model | Seeds | Params | ID 1h | ID 10h | ID 24h | ID 120h | Surv1460h | GalFam 24h | GW 6h | Tr30N 24h | b1 inf (ms) | bL fwd (ms) | Ratio | compact90 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def fmt(vals: List[float], prec: int = 4) -> str:
        clean = [x for x in vals if not np.isnan(x)]
        if not clean:
            return "nan"
        if len(clean) == 1:
            return f"{clean[0]:.{prec}f}"
        return f"{np.mean(clean):.{prec}f}±{np.std(clean, ddof=0):.{prec}f}"

    for m in models:
        smap = by_model[m]
        seeds = sorted(smap.keys())
        vals = [smap[s] for s in seeds]
        f1 = float(np.nanmean([v["b1_inf_ms"] for v in vals]))
        f16 = float(np.nanmean([v["b16_fwd_ms"] for v in vals]))
        c90_vals = [v["compact90_rms"] if not np.isnan(v["compact90_rms"]) else v["mech90_rms"] for v in vals]
        c90 = float(np.nanmean(c90_vals)) if any(not np.isnan(x) for x in c90_vals) else float("nan")
        c90_s = "nan" if np.isnan(c90) else f"{c90:.2e}"
        gf_vals = [v["galf_24h"] if not np.isnan(v["galf_24h"]) else v["gal_24h"] for v in vals]
        lines.append(
            f"| `{m}` | {len(seeds)} ({','.join(map(str, seeds))}) | {int(vals[0]['n_params']):,} | "
            f"{fmt([v['id_1h'] for v in vals])} | {fmt([v['id_10h'] for v in vals])} | "
            f"{fmt([v['id_24h'] for v in vals])} | {fmt([v['id_120h'] for v in vals])} | "
            f"{fmt([v['long_surv_h'] for v in vals], 0)} | {fmt(gf_vals, 3)} | "
            f"{fmt([v['gw_6h'] for v in vals])} | {fmt([v['tr30N_24h'] for v in vals])} | "
            f"{f1:.2f} | {f16:.2f} | {f16/base_b16:.2f}x | {c90_s} |"
        )

    # Paired head-to-head comparisons across shared seeds!
    def add_paired(a: str, b: str, title: str):
        if a not in by_model or b not in by_model:
            return
        shared = sorted(set(by_model[a].keys()) & set(by_model[b].keys()))
        if not shared:
            return
        lines.append(f"\n## Paired Head-to-Head: `{a}` vs `{b}` (shared seeds: {shared})\n")
        lines.append("| Metric | `" + a + "` | `" + b + "` | Relative Gain (`+` = `" + a + "` better) | Per-seed wins |")
        lines.append("|---|---:|---:|---:|---|")
        for key, label in [
            ("id_1h", "ID 1h rel L2"),
            ("id_10h", "ID 10h rel L2"),
            ("id_24h", "ID 24h rel L2"),
            ("id_120h", "ID 120h rel L2"),
            ("long_surv_h", "1460h mean survival (h, higher=better)"),
            ("gal_24h", "OOD Galewsky 24h rel L2"),
            ("galf_24h", "OOD Galewsky Family (4 jets) 24h rel L2"),
            ("gw_6h", "OOD GWave 6h rel L2"),
            ("gw_24h", "OOD GWave 24h rel L2"),
            ("gwf_24h", "OOD GWave Family (4 waves) 24h rel L2"),
            ("tr30N_24h", "ID 24h 30N transport"),
            ("b1_inf_ms", "b1 inf latency (ms)"),
            ("b16_fwd_ms", "bL fwd latency (ms)"),
        ]:
            va = [by_model[a][s][key] for s in shared]
            vb = [by_model[b][s][key] for s in shared]
            if all(np.isnan(x) for x in va) or all(np.isnan(y) for y in vb):
                continue
            higher_better = (key == "long_surv_h")
            gains = [
                (100.0 * (x - y) / max(abs(y), 1e-12)) if higher_better else (100.0 * (y - x) / max(abs(y), 1e-12))
                for x, y in zip(va, vb) if not (np.isnan(x) or np.isnan(y))
            ]
            wins = sum(1 for x, y in zip(va, vb) if not (np.isnan(x) or np.isnan(y)) and ((x > y) if higher_better else (x < y)))
            lines.append(
                f"| {label} | {fmt(va)} | {fmt(vb)} | **{np.mean(gains):+.2f}%** ({', '.join(f'{g:+.1f}%' for g in gains)}) | {wins}/{len(gains)} |"
            )

    add_paired("lsfc_learned_a10", "lsfc_fixed_a10", "Pure Rank-6 Subspace (alpha=1.0)")
    add_paired("lsfc_learned", "lsfc_fixed", "Full-Span LSFC (alpha=0.85)")
    add_paired("lsfc_learned", "v61_hdiv_conv350", "LSFC-Learned vs CoRe-NO v6.1 (fp32, max_iter=350)")
    add_paired("lsfc_learned", "v61_hdiv_fp64", "LSFC-Learned vs Exact CoRe-NO v6.1 (fp64, tol=1e-10)")
    add_paired("lsfc_learned", "direct_fv_fct", "LSFC-Learned vs Matched DirectFV+FCT")
    add_paired("lsfc_fixed", "v61_hdiv_conv350", "LSFC-Fixed vs CoRe-NO v6.1 (fp32, max_iter=350)")
    add_paired("lsfc_fixed", "v61_hdiv_fp64", "LSFC-Fixed vs Exact CoRe-NO v6.1 (fp64, tol=1e-10)")
    add_paired("lsfc_fixed", "direct_fv_fct", "LSFC-Fixed vs Matched DirectFV+FCT")

    report = "\n".join(lines) + "\n"
    print(report)
    if args.out_md:
        Path(args.out_md).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
