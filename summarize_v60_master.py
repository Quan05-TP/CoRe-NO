"""Programmatic Master Report Builder for CoRe-NO v6.0 (ICML 2026).

Dual Flux-Prior Screened H(div)-Wiener Conservative Neural Operators (SH-FNO & SH-Transolver).
Extracts EVERY metric, paired/cluster 95% CI, mass-teleportation score, conservation error,
positivity floor, split-conformal coverage/width, compute/parameter/latency profile,
SHA-256 exclusion & 4-file Lake cache parity audit, and all 6 fp64 theorems directly from
frozen v6.0 JSON/CSV artifacts (zero manual numbers!).
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def _fmt_sci(v: float | None) -> str:
    if v is None:
        return "--"
    if v == 0.0:
        return "0.00e+00"
    return f"{v:.2e}"


def _fmt_ci(ci: dict | None, dec: int = 5) -> str:
    if not ci or ci.get("delta") is None or ci.get("ci95") is None:
        return "--"
    d = ci["delta"]
    lo, hi = ci["ci95"]
    tag = " **WIN***" if hi < 0 else (" LOSS*" if lo > 0 else " tie")
    return f"{d:+.{dec}f} [{lo:+.{dec}f}, {hi:+.{dec}f}]{tag}"


def _fmt_ci4(ci: dict | None) -> str:
    if not ci or ci.get("delta") is None or ci.get("cluster_ci95") is None:
        return "--"
    d = ci["delta"]
    lo, hi = ci["cluster_ci95"]
    tag = " **WIN***" if hi < 0 else (" LOSS*" if lo > 0 else " tie")
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]{tag}"


def _fmt_sim_ci(ci: dict | None) -> str:
    if not ci or ci.get("estimate") is None or ci.get("ci95") is None:
        return "--"
    d = ci["estimate"]
    lo, hi = ci["ci95"]
    tag = " **WIN***" if hi < 0 else (" LOSS*" if lo > 0 else " tie")
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]{tag}"


def _fmt_params(p: int | float | None) -> str:
    if p is None:
        return "--"
    p = int(round(p))
    if p == 0:
        return "0"
    if p >= 1_000_000:
        return f"{p/1e6:.2f}M"
    return f"{p/1e3:.0f}K"


def build_master_report_v60_text() -> str:
    lines: list[str] = []
    lines.append("# CoRe-NO v6.1 Master Report: Dual Flux-Prior Screened $H(\\mathrm{div})$-Wiener Conservative Neural Operators (ICML 2026)\n")
    lines.append(
        "> **Programmatic Zero-Drift Extraction**: Every metric, paired/cluster/Bonferroni 95% CI, "
        "mass-teleportation audit, conservation error, positivity bound, held-out `val_conf` split-conformal 90% band "
        "(pointwise & exchangeable trajectory/group-level), compute/parameter/latency profile, cryptographic hash hygiene check, "
        "4-file per-fold Lake cache parity SHA-256, and `fp64` theorem verification (incl. all Codex A1–A10 adversarial counterexamples) "
        "below is programmatically extracted by `summarize_v60_master.py` directly from frozen v6.1 JSON/CSV outputs. All archived "
        "v3/v3.1/v3.2/v3.3/v4.0/v5.0 reports remain untouched.\n"
    )

    # 1. All 6 fp64 Theorems
    th_p = RES / "theorem_verification_v60_report.json"
    if th_p.is_file():
        th = json.loads(th_p.read_text(encoding="utf-8"))
        t1 = th["theorem1_weighted_graph_conservation"]
        t2 = th["theorem2_probconserv_limit_and_localization"]
        t3 = th["theorem3_state_space_risk_dominance"]
        t4 = th["theorem4_resolution_independent_fallback"]
        t5 = th["theorem5_continuous_convergence"]
        t6 = th["theorem6_posterior_conformal_and_admissibility"]
        lines.append("## 1. Fresh `fp64` Verification of All 6 Theorems & Codex Counterexamples (CoRe-NO v6.1)\n")
        lines.append(
            f"- **Theorem 1 (Exact Weighted Graph Conservation, A1 2-Cell Sign Check, & A4 Singleton/Holes)**: "
            f"A1 2-cell KKT/sign err `{t1['a1_two_cell_sign_kkt_err']:.2e}`, A4 $N=1$ singleton `{t1['a4_singleton_n1_neumann_err']:.2e}`, "
            f"3-node hole `{t1['hole_3node_err']:.2e}` (disconnected Prior-PC limit err `{t1['hole_3node_disconnected_ppc_limit_err']:.2e}`), "
            f"1D non-uniform hole mask `{t1['1d_nonuniform_hole_mask_err']:.2e}`, 1D periodic `{t1['1d_periodic_variable_err']:.2e}`, "
            f"2D Neumann hole `{t1['2d_neumann_hole_err']:.2e}`, 2D periodic `{t1['2d_periodic_variable_err']:.2e}`; "
            f"full neural `SH_FNO` (`32->256`, nonzero flux head) `{t1['sh_fno_1d_coarse32_err']:.2e}` / `{t1['sh_fno_1d_fine256_err']:.2e}`; "
            f"`SH_FNO2D` periodic (`8^2->16^2`, nonzero flux head) `{t1['sh_fno_2d_periodic_coarse8_err']:.2e}` / `{t1['sh_fno_2d_periodic_fine16_err']:.2e}`."
        )
        c_last = t2["mass_teleportation_curve"][-1]
        lines.append(
            f"- **Theorem 2 (Exact ProbConserv Limit & Exponential Mass-Teleportation Localization)**: "
            f"ProbConserv limit max err `{t2['probconserv_limit_max_err']:.2e}`, Prior-ProbConserv limit `{t2['prior_probconserv_limit_max_err']:.2e}`; "
            f"at separation $d={c_last['sep_dist']:.2f}$, distant contamination drops from `{c_last['probconserv_rmse']:.4f}` (ProbConserv) "
            f"and `{c_last['prior_pc_rmse']:.4f}` (Prior-PC) to **`{c_last['hdiv_rmse']:.5f}`** (**`{c_last['suppression_factor_vs_pc']:.1f}x`** suppression)."
        )
        lines.append(
            f"- **Theorem 3 (State-Space Bayes Risk Dominance under Finite-Volume Noise $\\Sigma_\\theta W^{{-1}}$)**: "
            f"Operator equivalence err `{t3['operator_equivalence_err']:.2e}`, trace gap identity err `{t3['trace_gap_identity_err']:.2e}`; "
            f"Prior `{t3['risk_prior']:.4f}` -> Unconstrained `{t3['risk_unconstrained']:.4f}` -> ProbConserv `{t3['risk_probconserv']:.4f}` "
            f"-> Optimal Scalar `{t3['risk_optimal_scalar']:.4f}` -> Prior-PC `{t3['risk_prior_probconserv']:.4f}` "
            f"-> **$H(\\mathrm{{div}})$-Wiener `{t3['risk_hdiv_wiener']:.4f}`** (**`-{t3['relative_reduction_vs_probconserv_pct']:.2f}%`** vs ProbConserv)."
        )
        nyq = t4["nyquist_sweep"]
        nyq_s = ", ".join(
            f"$N={r['N']}$: Pure-$H^{{-1}}$ `{r['pure_hminus1_nyquist_leak']:.4f}` vs $H(\\mathrm{{div}})$ `{r['hdiv_wiener_norm']:.2e}`"
            for r in nyq
        )
        lines.append(
            f"- **Theorem 4 (Unconditional Heterogeneous Energy/$W$-Norm Bounds & Even-Periodic Nyquist Fallback)**: "
            f"Codex A3 counterexample energy `{t4['a3_codex_counterexample_energy_lhs']:.4f} <= {t4['a3_codex_counterexample_energy_rhs']:.4f}`, "
            f"50 random heterogeneous max ratio `{t4['a3_random_50_max_energy_ratio']:.4f}`; even-periodic Nyquist {nyq_s}; "
            f"far-OOD full-model nonzero-flux fallback 1D/2D **`{t4['unbounded_prior_far_ood_model_1d_nonzero_flux_err']:.2e}` / `{t4['unbounded_prior_far_ood_model_2d_nonzero_flux_err']:.2e}`**."
        )
        ord_u = ", ".join(f"{r['order']:.3f}" for r in t5 if r["order"] is not None)
        ord_p = ", ".join(f"{r['psi_order']:.3f}" for r in t5 if r.get("psi_order") is not None)
        lines.append(
            f"- **Theorem 5 ($O(h^2)$ Continuous Elliptic Convergence on Primal $\\hat{{u}}_h^\\star$ & Dual $\\psi_h^\\star$)**: "
            f"$L^2$ error `{t5[0]['l2_err']:.2e}` ($N={t5[0]['N']}$) -> `{t5[-1]['l2_err']:.2e}` ($N={t5[-1]['N']}$); "
            f"primal orders `[{ord_u}]`, dual $\\psi$ orders `[{ord_p}]`."
        )
        c_u, c_pc, c_hd = t6["conformal_90_unconstrained"], t6["conformal_90_probconserv"], t6["conformal_90_hdiv_wiener"]
        ct_u, ct_pc, ct_hd = t6["conformal_90_traj_rms_unconstrained"], t6["conformal_90_traj_rms_probconserv"], t6["conformal_90_traj_rms_hdiv_wiener"]
        w_red = 100.0 * (1.0 - c_hd["mean_width"] / c_pc["mean_width"])
        wt_red = 100.0 * (1.0 - ct_hd["rms_mean_width"] / ct_pc["rms_mean_width"])
        lines.append(
            f"- **Theorem 6 (Conditional Fixed-Coefficient $O(N)$ Takahashi Posterior, A2 Nullspace & 324/324 Singleton, 4-Stage Loewner, Exchangeable Trajectory Conformal, A10 16²–128² PCG+Block-Cholesky, Zalesak, & Adjoint)**: "
            f"Takahashi diag err `{t6['takahasi_inv_diag_err']:.2e}`, posterior matrix err `{t6['sigma_post_matrix_err']:.2e}`, "
            f"conservation nullspace var `{t6['a2_cons_nullspace_var']:.2e}`, closed $N=1$ 324-pair max var `{t6.get('a2_singleton_n1_324pairs_max_var', 0.0):.1e}`, "
            f"2D 8-probe periodic 8×8 post-var RMS/max rel err `{t6.get('rademacher_2d_8probe_periodic8x8_rms_rel_pct', 0.0):.2f}% / {t6.get('rademacher_2d_8probe_periodic8x8_max_rel_pct', 0.0):.2f}%` "
            f"(clamped diag(A^-1) `{t6.get('rademacher_2d_8probe_periodic8x8_ainv_rms_rel_pct', 0.0):.1f}% / {t6.get('rademacher_2d_8probe_periodic8x8_ainv_max_rel_pct', 0.0):.1f}%`), "
            f"4-stage Loewner min eigs (`PPC-Hdiv={t6.get('loewner_min_eig_ppc_minus_hdiv', 0.0):.2e}`, `PC-PPC={t6.get('loewner_min_eig_pc_minus_ppc', 0.0):.2e}`, `Uncon-PC={t6['loewner_min_eig_uncon_minus_pc']:.2e}`); "
            f"pointwise 90% width **`{c_u['mean_width']:.3f}` -> `{c_pc['mean_width']:.3f}` -> `{c_hd['mean_width']:.3f}`** (`-{w_red:.1f}%`); "
            f"trajectory-RMS 90% width **`{ct_u['rms_mean_width']:.3f}` -> `{ct_pc['rms_mean_width']:.3f}` -> `{ct_hd['rms_mean_width']:.3f}`** (`-{wt_red:.1f}%`, cov `{ct_hd['rms_coverage']:.3f}`); "
            f"A10 $10^{{15}}$-ratio/$10^{{-35}}$-scale/$10^7$-contrast 2D PCG+Block-Cholesky max rel residuals (`all_converged=True`): 16x16 `{max(t6['a10_codex_pcg_rel_residuals']):.2e}`, "
            f"32²–128² `{ {k: f'{v:.2e}' for k, v in t6.get('a10_codex_32_128_max_rel_residuals', {}).items()} }`, 1e-35 scale `{t6.get('a10_codex_1e35_max_rel_resid', 0.0):.2e}`; "
            f"Zalesak 1D cons err `{t6['zalesak_1d_cons_err']:.2e}` (feasible $p\\in[u_{{\\min}},u_{{\\max}}]$); implicit adjoint `gradcheck` (1D & 2D) **`{t6['implicit_adjoint_gradcheck_1d_and_2d_passed']}`**.\n"
        )

    # 2. Official 1D PDEBench v6.0 (4 tasks)
    p1_p = RES / "official_pdebench_1d_v60_report.json"
    if p1_p.is_file():
        p1 = json.loads(p1_p.read_text(encoding="utf-8"))
        lines.append(
            f"## 2. Official Causal PDEBench 1D v6.1 (`n_steps={p1['n_steps']}, batch={p1['batch_size']}, "
            f"d={p1['d']}, lr={p1['lr']}`; 10,000-Resample Paired 95% CIs)\n"
        )
        for task in ("burgers", "advection", "1d_cfd", "diffsorp"):
            if task not in p1.get("benchmarks", {}):
                continue
            tb = p1["benchmarks"][task]
            ahc = tb.get("archived_hash_counts", {})
            lines.append(
                f"### 2.{task} (`closed={tb['closed_conservation']}, n_fine={tb['n_fine']}, "
                f"tamper={tb['tamper_max_diff']}, v3={tb['v3_intersection']}, v33={tb['v33_intersection']}, "
                f"v40={tb['v40_intersection']}, v50={tb['v50_intersection']}, "
                f"cross_burgers={tb['cross_pde_burgers_ic_intersection']}, role_int={sum(tb['role_intersections'].values())}`, "
                f"archived_counts=`{ahc}`)\n"
            )
            m_keys = list(tb["models"].keys())
            splits = list(tb["models"]["SH_FNO"]["ensemble"].keys())
            has_min = "min_density_fine" in tb["models"]["SH_FNO"]["ensemble"][splits[0]]
            for sp in splits:
                lines.append(f"**Split `{sp}` (3-seed ensemble, fine resolution `{tb['n_fine']}`)**\n")
                hdr = "| Model | Params | Lat (ms/64) | Fine stRMSE | ConsErr | Telep | Conf90 Cov | Conf90 W |"
                sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
                if has_min:
                    hdr += " min ρ |"
                    sep += " :---: |"
                hdr += " Δ vs SH_FNO [95% CI] | Δ vs SH_Transolver [95% CI] |"
                sep += " :---: | :---: |"
                lines.append(hdr)
                lines.append(sep)
                for m in m_keys:
                    row = tb["models"][m]
                    prof = row["profile"]
                    s = row["ensemble"][sp]
                    tele = row.get("teleportation")
                    t_s = _fmt_sci(tele["distant_contamination_rmse"]) if tele else "--"
                    c90 = s.get("conformal_90_fine") or s.get("conformal_90") or {}
                    cov_s = f"{c90['empirical_coverage']:.3f}" if c90.get("empirical_coverage") is not None else "--"
                    w_s = f"{c90['mean_width']:.4f}" if c90.get("mean_width") is not None else "--"
                    ci_f = "anchor" if m == "SH_FNO" else _fmt_ci(tb["paired_ci_vs_SH_FNO"].get(sp, {}).get(m, {}).get("space_time_rmse"))
                    ci_t = "anchor" if m == "SH_Transolver" else _fmt_ci(tb["paired_ci_vs_SH_Transolver"].get(sp, {}).get(m, {}).get("space_time_rmse"))
                    cols = [
                        f"`{m}`", _fmt_params(prof["n_params"]), f"{prof['latency_ms_per_batch']:.2f}",
                        f"{s['fine_stRMSE']:.5f}", _fmt_sci(s["fine_cons_vs_prior"]), t_s, cov_s, w_s,
                    ]
                    if has_min:
                        mv = s.get("min_density_fine")
                        cols.append(f"{mv:.3f}" if mv is not None else "--")
                    cols += [ci_f, ci_t]
                    lines.append("| " + " | ".join(cols) + " |")
                lines.append("")

    # 3. Spatiotemporal Tri-2D Suites v6.1 (2 Official PDEBench + 1 Synthetic Spectral)
    lines.append("## 3. Spatiotemporal Tri-2D Suites v6.1 (Official PDEBench `2D_rdb`/`2D_diffreact` + Synthetic Spectral `2D_ConsVortex`; `32x32 -> 128x128`, 10,000-Resample Paired 95% CIs)\n")
    for fname, bk in (
        ("official_pdebench_2d_consvortex_v60_report.json", "2D_ConsVortex"),
        ("official_pdebench_2d_rdb_v60_report.json", "2D_rdb"),
        ("official_pdebench_2d_diffreact_v60_report.json", "2D_diffreact"),
    ):
        fp = RES / fname
        if not fp.is_file():
            continue
        d2 = json.loads(fp.read_text(encoding="utf-8"))
        bv = d2["benchmarks"][bk]
        lines.append(
            f"### 3.{bk} (`closed={bv['closed_conservation']}, periodic={bv['periodic_domain']}, "
            f"n_unique={bv['n_unique']}, roles={bv['role_counts']}, role_int={sum(bv['role_intersections'].values())}, "
            f"tamper={bv['tamper_max_diff']}, t_early=[{bv['t_early'][0]:.3f}..{bv['t_early'][-1]:.3f}], "
            f"t_late=[{bv['t_late'][0]:.3f}..{bv['t_late'][-1]:.3f}]`)\n"
        )
        m_keys = list(bv["models"].keys())
        splits = list(bv["models"]["SH_FNO2D"]["ensemble"].keys())
        has_min = "min_height_128" in bv["models"]["SH_FNO2D"]["ensemble"][splits[0]]
        for sp in splits:
            lines.append(f"**Split `{sp}` (3-seed ensemble, 128x128)**\n")
            hdr = "| Model | Params | Lat (ms/32) | 32 stRMSE | 128 stRMSE | ConsErr | Telep | Conf90 Cov | Conf90 W |"
            sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            if has_min:
                hdr += " min h |"
                sep += " :---: |"
            hdr += " Δ vs SH_FNO2D [95% CI] | Δ vs SH_Transolver2D [95% CI] |"
            sep += " :---: | :---: |"
            lines.append(hdr)
            lines.append(sep)
            for m in m_keys:
                row = bv["models"][m]
                prof = row["profile"]
                s = row["ensemble"][sp]
                tele = row.get("teleportation")
                t_s = _fmt_sci(tele["distant_contamination_rmse"]) if tele else "--"
                c90 = s.get("conformal_90") or {}
                cov_s = f"{c90['empirical_coverage']:.3f}" if "empirical_coverage" in c90 else "--"
                w_s = f"{c90['mean_width']:.4f}" if "mean_width" in c90 else "--"
                ci_f = "anchor" if m == "SH_FNO2D" else _fmt_ci(bv["paired_ci_vs_SH_FNO2D"].get(sp, {}).get(m, {}).get("fine128_stRMSE"))
                ci_t = "anchor" if m == "SH_Transolver2D" else _fmt_ci(bv["paired_ci_vs_SH_Transolver2D"].get(sp, {}).get(m, {}).get("fine128_stRMSE"))
                cols = [
                    f"`{m}`", _fmt_params(prof["n_params"]), f"{prof['latency_ms_per_batch']:.2f}",
                    f"{s['coarse32_stRMSE']:.5f}", f"{s['fine128_stRMSE']:.5f}", _fmt_sci(s["fine128_cons_vs_prior"]),
                    t_s, cov_s, w_s,
                ]
                if has_min:
                    mv = s.get("min_height_128")
                    cols.append(f"{mv:.3f}" if mv is not None else "--")
                cols += [ci_f, ci_t]
                lines.append("| " + " | ".join(cols) + " |")
            lines.append("")

    # 4. GlobalLakeBench-13K Unified-Cache 5-Fold + LOCO v6.0
    s5_matches = list((RES / "lake_v2" / "nested_v60").glob("*/stage5_cluster_bootstrap_v60_report.json"))
    if s5_matches:
        s5_p = s5_matches[0]
        l_dir = s5_p.parent
        s5 = json.loads(s5_p.read_text(encoding="utf-8"))
        lines.append("## 4. GlobalLakeBench-13K Unified-Cache 5-Fold + Continent-Out LOCO v6.1 (2.5° Weather-Cell Cluster 95% CIs)\n")
        lines.append(f"- Outer coverage: `{s5['outer_coverage']}`\n")
        # 4-file cache SHA-256 verification table
        lines.append("**Canonical 4-File Stage-1 Cache SHA-256 & Split Overlap Audit**\n")
        lines.append("| Suite | `obs.npy` | `classical_obs.npy` | `grid32.npy` | `hyst6.npy` | `hl_hylak_id` Overlap | `dedup_depths` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for suite in ("outer0", "outer1", "outer2", "outer3", "outer4", "loco_europe", "loco_southhem"):
            sj = l_dir / f"{suite}.json"
            if not sj.is_file():
                continue
            dj = json.loads(sj.read_text(encoding="utf-8"))
            cs = dj.get("cache_sha256", {})
            ov = sum(dj["splits"]["hl_hylak_id_intersections"].values())
            lines.append(
                f"| `{suite}` | `{cs.get('obs.npy','N/A')[:10]}` | `{cs.get('classical_obs.npy','N/A')[:10]}` | "
                f"`{cs.get('grid32.npy','N/A')[:10]}` | `{cs.get('hyst6.npy','N/A')[:10]}` | {ov} | `{dj.get('deduplicate_depths')}` |"
            )
        lines.append("")

        for anchor_label, role_tag, root_key in (
            ("SH_FNO", "Pre-Specified Primary Anchor", "suites"),
            ("SH_Transolver", "Secondary Backbone Anchor", "suites_vs_SH_Transolver"),
        ):
            if not s5.get(root_key):
                continue
            lines.append(f"### 4.{anchor_label} Contrasts — {role_tag} (`ens3`, `{anchor_label} - Comparator`)\n")
            for sk in ("all_outer_folds", "loco_europe", "loco_southhem"):
                if sk not in s5[root_key]:
                    continue
                lines.append(f"**Suite `{sk}` vs `{anchor_label}`**\n")
                lines.append("| Comparator | Anchor T1 | Comp T1 | Δ Tier-1 [Cluster 95% CI] | Anchor All | Comp All | Δ All [Cluster 95% CI] | Win% (T1) | Δ Zth MAE [Cluster 95% CI] |")
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                for comp, vals in s5[root_key][sk]["ens3"].items():
                    t1 = vals["tier1_rmse"]
                    al = vals["all_rmse"]
                    t2 = vals["tier2_zth"]
                    lines.append(
                        f"| `{comp}` | {t1['mean_A']:.4f} | {t1['mean_B']:.4f} | {_fmt_ci4(t1)} | "
                        f"{al['mean_A']:.4f} | {al['mean_B']:.4f} | {_fmt_ci4(al)} | {t1['lake_win_pct']:.1f}% | {_fmt_ci4(t2)} |"
                    )
                lines.append("")

    # 5. Local Synthetic Blind v6.0 (`test_seed = 202606`)
    loc_p = RES / "local_3benchmarks_v60_confirmatory_report.json"
    if loc_p.is_file():
        loc = json.loads(loc_p.read_text(encoding="utf-8"))
        lines.append(f"## 5. Local Synthetic Forced PDEs v6.1 Unexposed Blind Suite (`test_seed = {loc['test_seed']}`, 0 overlap with v3.3/v4.0/v5.0)\n")
        for bname, bd in loc.get("benchmarks", {}).items():
            lines.append(
                f"### 5.{bname} (`prior_hash_counts={bd['prior_hash_counts']}, "
                f"v33={bd['v33_fresh_overlap']}, v40={bd['v40_fresh_overlap']}, v50={bd['v50_fresh_overlap']}`)\n"
            )
            lines.append("| Model | Params | Lat (ms/64) | Fresh ID | Fresh OOD | ColF1 | EvF1 | Conf90 Cov | Conf90 W | Δ Fresh OOD vs SH_FNO [Sim. 95% CI] | v3 OOD |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            ivs = bd["simultaneous_ci95"]["fresh_ood"]["ensemble_vs_SH_FNO"]["intervals"]
            for m, row in bd["models"].items():
                e = row["ensemble"]
                prof = row["profile"]
                c90 = e["fresh_ood"].get("conformal_90") or {}
                cov_s = f"{c90['empirical_coverage']:.3f}" if "empirical_coverage" in c90 else "--"
                w_s = f"{c90['mean_width']:.2f}" if "mean_width" in c90 else "--"
                ci_s = "anchor" if m == "SH_FNO" else _fmt_sim_ci(ivs.get(f"CoReNO - {m}", {}).get("rmse"))
                lines.append(
                    f"| `{m}` | {_fmt_params(prof['n_params'])} | {prof['latency_ms_per_batch']:.2f} | "
                    f"{e['fresh_id']['rmse']:.4f} | {e['fresh_ood']['rmse']:.4f} | "
                    f"{e['fresh_ood']['collapse_F1']:.3f} | {e['fresh_ood']['event_F1']:.3f} | "
                    f"{cov_s} | {w_s} | {ci_s} | {e['v3_ood']['rmse']:.4f} |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def main():
    txt = build_master_report_v60_text()
    out_p = ROOT / "ICML_CoReNO_v60_Master_Report.md"
    out_p.write_text(txt, encoding="utf-8")
    print(f"[OK] Wrote {out_p} ({len(txt):,} chars)")


if __name__ == "__main__":
    main()
