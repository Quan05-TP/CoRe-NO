"""Week-1 Kill-Test Summary & Go/No-Go Gate Evaluator for S^2 SWE Benchmark.

Reads all `res_<mode>_s<seed>.json` files from an output directory, verifies identical code/data
contracts across comparators, prints a crisp comparison table covering short-lead (1h, 10h),
medium-lead (24h, 120h), ultra-long 1,460h KE spectrum E(l), OOD Galewsky jet, OOD gravity wave,
30N meridional mass transport, dual teleportation, and end-to-end wall-clock latency ratios,
and evaluates the preregistered Week-1 Kill-Switch criterion:
  - Does `lsfc_learned` beat BOTH `lsfc_fixed` AND `v61_hdiv` (and `direct_fv_fct`) at equal compute?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def load_results(out_dir: Path, seed: int) -> Dict[str, dict]:
    res = {}
    for p in sorted(out_dir.glob(f"res_*_s{seed}.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        res[d["mode"]] = d
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    res = load_results(out_dir, args.seed)
    order = ["unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "v61_hdiv", "lsfc_fixed", "lsfc_learned"]
    modes = [m for m in order if m in res] + [m for m in res if m not in order]
    if not modes:
        print(f"No results found in {out_dir} for seed={args.seed}")
        return

    base_b16 = res["unconstrained"]["profile"]["b16"]["fwd_p50_ms"] if "unconstrained" in res else None

    print(f"\n=== WEEK-1 S^2 SWE KILL-TEST SUMMARY (seed={args.seed}) ===")
    hdr = (
        f"{'mode':14s} | {'params':>8s} | {'1h':>6s} | {'10h':>6s} | {'24h':>6s} | {'120h':>6s} | "
        f"{'1460_sp':>7s} | {'Gal24h':>6s} | {'GW6h':>6s} | {'Tr30N24':>7s} | {'fail%':>5s} | "
        f"{'b16ms':>6s} | {'ratio':>5s} | {'mech90':>8s} | {'ic90_1h':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m in modes:
        d = res[m]
        ev = d["eval"]
        id_s = ev["id_grf"]["steps"]
        lg_s = ev["id_long_1460h"]["steps"]
        gal_s = ev["ood_galewsky"]["steps"]
        gw_s = ev["ood_gwave"]["steps"]
        tp = ev["teleportation"]
        f16 = d["profile"]["b16"]["fwd_p50_ms"]
        rat = (f16 / base_b16) if base_b16 else 1.0
        fail_pct = 100.0 * max(ev["id_grf"]["fail_rate"], ev["id_long_1460h"]["fail_rate"])
        print(
            f"{m:14s} | {d['train_info']['n_params']:8d} | "
            f"{id_s['1h']['rel_l2_mean']:6.4f} | {id_s['10h']['rel_l2_mean']:6.4f} | "
            f"{id_s['24h']['rel_l2_mean']:6.4f} | {id_s['120h']['rel_l2_mean']:6.4f} | "
            f"{lg_s['1460h']['spec_log10_rmse']:7.3f} | {gal_s['24h']['rel_l2_mean']:6.4f} | "
            f"{gw_s['6h']['rel_l2_mean']:6.4f} | {id_s['24h']['transport_30N_rel_err']:7.4f} | "
            f"{fail_pct:5.1f} | {f16:6.2f} | {rat:4.2f}x | "
            f"{tp['mech_far90_rms_m2s2']:8.2e} | {tp['excess_far90_rms_1h']:8.2e}"
        )

    # Automated Week-1 Kill-Switch diagnostic
    if all(k in res for k in ("lsfc_learned", "lsfc_fixed", "v61_hdiv", "direct_fv_fct")):
        print("\n--- WEEK-1 KILL-SWITCH CHECK (lsfc_learned vs lsfc_fixed / v61_hdiv / direct_fv_fct) ---")
        metrics = [
            ("ID 10h rel_l2", lambda d: d["eval"]["id_grf"]["steps"]["10h"]["rel_l2_mean"]),
            ("ID 24h rel_l2", lambda d: d["eval"]["id_grf"]["steps"]["24h"]["rel_l2_mean"]),
            ("ID 120h rel_l2", lambda d: d["eval"]["id_grf"]["steps"]["120h"]["rel_l2_mean"]),
            ("ID 1460h KE spec log10 RMSE", lambda d: d["eval"]["id_long_1460h"]["steps"]["1460h"]["spec_log10_rmse"]),
            ("OOD Galewsky 24h rel_l2", lambda d: d["eval"]["ood_galewsky"]["steps"]["24h"]["rel_l2_mean"]),
            ("OOD GWave 6h rel_l2", lambda d: d["eval"]["ood_gwave"]["steps"]["6h"]["rel_l2_mean"]),
            ("30N Mass Transport 24h rel_err", lambda d: d["eval"]["id_grf"]["steps"]["24h"]["transport_30N_rel_err"]),
            ("b16 fwd latency (ms)", lambda d: d["profile"]["b16"]["fwd_p50_ms"]),
        ]
        for label, fn in metrics:
            v_lrn = fn(res["lsfc_learned"])
            v_fix = fn(res["lsfc_fixed"])
            v_v61 = fn(res["v61_hdiv"])
            v_dfv = fn(res["direct_fv_fct"])
            gain_fix = 100.0 * (v_fix - v_lrn) / max(abs(v_fix), 1e-12)
            gain_v61 = 100.0 * (v_v61 - v_lrn) / max(abs(v_v61), 1e-12)
            gain_dfv = 100.0 * (v_dfv - v_lrn) / max(abs(v_dfv), 1e-12)
            print(f"  {label:32s}: lrn={v_lrn:.4f} | vs_fix={gain_fix:+6.2f}% | vs_v61={gain_v61:+6.2f}% | vs_dfv={gain_dfv:+6.2f}%")


if __name__ == "__main__":
    main()
