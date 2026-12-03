"""Native-depth lake evaluator adapted from GlobalLakeBench common_data_eval.
Includes per-lake strict turnover counts for paired weather-cell resampling.
"""
from __future__ import annotations
import datetime as dt
import math
import time
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import torch

def morphology_profile(depth, observed, predicted):
    """Sort depths and average replicate temperatures for shape/turnover metrics."""
    if np.all(np.diff(depth) > 0):
        return depth, observed, predicted
    z, inv, count = np.unique(depth, return_inverse=True, return_counts=True)
    return z, np.bincount(inv, weights=observed)/count, np.bincount(inv, weights=predicted)/count


def evaluate_predictions_all_tiers(
    pred_temp: np.ndarray,
    packed: Dict[str, torch.Tensor],
    bench: pd.DataFrame,
    g_to_idx: Dict[int, int],
    eval_group_mask: np.ndarray,
    obs_subset_indices: Optional[np.ndarray] = None,
    return_per_group: bool = True,
    deduplicate_depths: bool = True,
) -> Tuple[Dict, Optional[pd.DataFrame]]:
    """Exact GlobalLakeBench-13K multi-tier evaluator (ZERO 1-day dilution, 100% compatible with 11/25 event_stats!).
    pred_temp: float32 array aligned to packed['temp'] (all 5,623,690 obs) OR to eval profiles.
    eval_group_mask: boolean mask over `bench` rows (length 13,209) specifying which groups to evaluate.
    """
    from common_data_eval import scan_shape, EPOCH, event_stats
    t0 = time.time()
    starts = packed['prof_starts'].numpy()
    ends = packed['prof_ends'].numpy()
    p_grp = packed['prof_group'].numpy()
    p_day = packed['prof_day'].numpy()
    z_all = packed['depth'].numpy()
    t_all = packed['temp'].numpy()

    eval_groups = set(bench.loc[eval_group_mask, 'group'].values.tolist())
    # Pre-fetch per-group external max depth (for exact 11/25 seasonal turnover eligibility) & lat
    # Note: for Tier-3A strict turnover in GlobalLakeBench, match audit_13k_benchmark/evaluate_new:
    # z[0] <= 2, z[-1] >= 0.7 * max_h_ext, abs(lat) >= 23.5, month in (3,4,5,9,10,11)
    # Use bench['max_h'] (exact 11/25 max_depth_external) so Tier-3A aligns 100% with historical 11/25 AND also compute Broad Tier-3C!
    g_max_h = dict(zip(bench['group'].values, bench['max_h'].values))
    g_lat = dict(zip(bench['group'].values, bench['lat'].values))

    # Group contiguous profile ranges
    g_changes = np.flatnonzero(np.r_[True, p_grp[1:] != p_grp[:-1], True])

    rows = []
    events_strict = []
    events_broad = []
    # Also track spring vs autumn for Tier-3B & winter inverse F1 for Tier-4A
    winter = {}

    for gi in range(len(g_changes) - 1):
        a, b = g_changes[gi], g_changes[gi + 1]
        g = int(p_grp[a])
        if g not in eval_groups:
            continue
        obs_lo, obs_hi = starts[a], ends[b - 1]
        z_g = z_all[obs_lo:obs_hi]
        t_g = t_all[obs_lo:obs_hi].astype(np.float64)
        p_g = pred_temp[obs_lo:obs_hi].astype(np.float64)
        diff = p_g - t_g

        n_pts = len(diff)
        sse = float(diff @ diff)
        bias = float(diff.mean())
        mid_m = (z_g >= 3.0) & (z_g <= 25.0)
        deep_m = z_g > 50.0
        mid_n = int(mid_m.sum())
        mid_sse = float(diff[mid_m] @ diff[mid_m]) if mid_n > 0 else 0.0
        deep_n = int(deep_m.sum())
        deep_sse = float(diff[deep_m] @ diff[deep_m]) if deep_n > 0 else 0.0

        # Profile shape, thermocline, FWHM, peak gradient, winter inverse, and turnover tracking
        strat_days = 0
        zth_abs = 0.0
        zth_hit1 = 0
        zth_hit2 = 0
        fwhm_abs = 0.0
        fwhm_n = 0
        grad_abs = 0.0
        grad_n = 0
        sh_tp = sh_fp = sh_fn = 0
        inv_tp = inv_fp = inv_fn = inv_sign_ok = inv_sign_tot = 0

        mh = g_max_h[g]
        lat_g = g_lat[g]
        has_mh = np.isfinite(mh) and mh > 0
        last_obs_s = last_pr_s = None
        last_obs_b = last_pr_b = None

        for p in range(a, b):
            lo, hi = starts[p], ends[p]
            zv = z_all[lo:hi]
            tv = t_all[lo:hi]
            pv = pred_temp[lo:hi]
            if deduplicate_depths:
                zv, tv, pv = morphology_profile(zv, tv, pv)
                truth = scan_shape(zv, tv)
                pr = scan_shape(zv, pv) if truth is not None else None
            else:
                # Historical sensitivity only: preserve scan's IEEE values at duplicate depths.
                with np.errstate(divide="ignore", invalid="ignore"):
                    truth = scan_shape(zv, tv)
                    pr = scan_shape(zv, pv) if truth is not None else None
            if truth is None:
                continue
            if pr is None:
                pr = (False, float(zv[len(zv) // 2]), bool(np.ptp(pv) <= 1.0))

            if truth[0]:
                de = abs(truth[1] - pr[1])
                zth_abs += de
                strat_days += 1
                if de <= 1.0:
                    zth_hit1 += 1
                if de <= 2.0:
                    zth_hit2 += 1
                # Peak gradient & FWHM comparison (exclude duplicate dz < 0.15m!)
                dz = np.diff(zv)
                sup = (dz >= 0.15) & (dz <= 4.0) & (zv[:-1] >= 0.5) & (zv[1:] <= 100.0)
                if sup.any():
                    gt = -np.diff(tv) / np.maximum(dz, 1e-4)
                    gp = -np.diff(pv) / np.maximum(dz, 1e-4)
                    pg_t = float(np.max(gt[sup]))
                    pg_p = float(np.max(gp[sup]))
                    grad_abs += abs(pg_p - pg_t)
                    grad_n += 1
                    ht = sup & (gt >= 0.5 * pg_t)
                    hp = sup & (gp >= 0.5 * max(pg_p, 0.1))
                    if ht.any() and hp.any():
                        it, ip = np.flatnonzero(ht), np.flatnonzero(hp)
                        fwhm_abs += abs((zv[ip[-1] + 1] - zv[ip[0]]) - (zv[it[-1] + 1] - zv[it[0]]))
                        fwhm_n += 1

            sh_tp += int(truth[0] and pr[0])
            sh_fp += int((not truth[0]) and pr[0])
            sh_fn += int(truth[0] and (not pr[0]))

            # Winter inverse stratification check
            if (zv[-1] - zv[0]) >= 3.0:
                t_inv = bool(tv[0] < 4.0 and (tv[-1] - tv[0]) >= 0.5)
                p_inv = bool(pv[0] < 4.0 and (pv[-1] - pv[0]) >= 0.5)
                inv_tp += int(t_inv and p_inv)
                inv_fp += int((not t_inv) and p_inv)
                inv_fn += int(t_inv and (not p_inv))
                if t_inv:
                    inv_sign_tot += 1
                    if pv[-1] > pv[0]:
                        inv_sign_ok += 1

            d = int(p_day[p])
            # Broad turnover (any strat -> iso within <=45d)
            for is_obs, desc in ((True, truth), (False, pr)):
                bef = last_obs_b if is_obs else last_pr_b
                if desc[0]:
                    bef = d
                elif desc[2]:
                    if bef is not None and 0 < d - bef <= 45:
                        events_broad.append((g, g, 'observed' if is_obs else 'predicted', bef, d))
                    bef = None
                if is_obs:
                    last_obs_b = bef
                else:
                    last_pr_b = bef

            # Strict seasonal turnover (EXACT 11/25 evaluate_new.py criterion!)
            if has_mh and zv[0] <= 2.0 and zv[-1] >= 0.7 * mh and abs(lat_g) >= 23.5:
                mo = (EPOCH + dt.timedelta(days=d)).month
                for is_obs, desc in ((True, truth), (False, pr)):
                    bef = last_obs_s if is_obs else last_pr_s
                    if desc[0]:
                        bef = d
                    elif desc[2]:
                        if bef is not None and 0 < d - bef <= 45 and mo in (3, 4, 5, 9, 10, 11):
                            events_strict.append((g, g, 'observed' if is_obs else 'predicted', bef, d))
                        bef = None
                    if is_obs:
                        last_obs_s = bef
                    else:
                        last_pr_s = bef

        winter[g] = (inv_tp,inv_fp,inv_fn,inv_sign_ok,inv_sign_tot)
        rows.append((
            g, n_pts, sse, math.sqrt(sse / max(n_pts, 1)), bias,
            mid_n, mid_sse, math.sqrt(mid_sse / mid_n) if mid_n > 0 else np.nan,
            deep_n, deep_sse, math.sqrt(deep_sse / deep_n) if deep_n > 0 else np.nan,
            strat_days, zth_abs / strat_days if strat_days > 0 else np.nan,
            zth_hit1 / strat_days if strat_days > 0 else np.nan,
            zth_hit2 / strat_days if strat_days > 0 else np.nan,
            fwhm_abs / fwhm_n if fwhm_n > 0 else np.nan,
            grad_abs / grad_n if grad_n > 0 else np.nan,
            sh_tp, sh_fp, sh_fn,
        ))

    gdf = pd.DataFrame(rows, columns=[
        'group', 'eval_n_pts', 'sse', 'rmse', 'bias',
        'mid_n', 'mid_sse', 'mid_rmse',
        'deep_n', 'deep_sse', 'deep_rmse',
        'strat_days', 'zth_mae', 'zth_hit1', 'zth_hit2',
        'fwhm_mae', 'grad_mae', 'sh_tp', 'sh_fp', 'sh_fn'
    ])
    gdf = gdf.merge(bench, on='group', how='left')

    ev_s_df = pd.DataFrame(events_strict, columns=['i', 'group', 'kind', 'start', 'end'])
    ev_b_df = pd.DataFrame(events_broad, columns=['i', 'group', 'kind', 'start', 'end'])

    counts = {}
    for group, events in ev_s_df.groupby("group"):
        observed = int((events.kind=="observed").sum())
        predicted = len(events)-observed
        tp = int(event_stats(events)["tp"]) if observed and predicted else 0
        assert 0 <= tp <= min(observed,predicted)
        counts[int(group)] = dict(tp=tp,fp=predicted-tp,fn=observed-tp)
    for key in ("tp","fp","fn"):
        gdf["turn_"+key] = [counts.get(int(g),{}).get(key,0) for g in gdf.group]

    def agg_tier(sub: pd.DataFrame, ev_df_s: pd.DataFrame, ev_df_b: pd.DataFrame) -> Dict:
        if len(sub) == 0:
            return {'n_groups': 0, 'n_cells':0, 'turn_strict':dict(tp=0,fp=0,fn=0,F1=None)}
        tp, fp, fn = int(sub['sh_tp'].sum()), int(sub['sh_fp'].sum()), int(sub['sh_fn'].sum())
        gs_set = set(sub['group'].values.tolist())
        es = ev_df_s[ev_df_s['group'].isin(gs_set)] if len(ev_df_s) else ev_df_s
        eb = ev_df_b[ev_df_b['group'].isin(gs_set)] if len(ev_df_b) else ev_df_b
        st_s = event_stats(es) if len(es) else dict(tp=0, fp=0, fn=0, F1=0.0, recall=0.0, precision=0.0, matched_midpoint_MAE_days=None, matched_interval_gap_days=None)
        strict_tp,strict_fp,strict_fn = (int(sub["turn_"+k].sum()) for k in ("tp","fp","fn"))
        den = 2*strict_tp+strict_fp+strict_fn
        st_s.update(tp=strict_tp,fp=strict_fp,fn=strict_fn,F1=2*strict_tp/den if den else None,
                    recall=strict_tp/max(1,strict_tp+strict_fn),precision=strict_tp/max(1,strict_tp+strict_fp))
        st_b = event_stats(eb) if len(eb) else dict(tp=0, fp=0, fn=0, F1=0.0, recall=0.0, precision=0.0, matched_midpoint_MAE_days=None, matched_interval_gap_days=None)
        return {
            'n_groups': int(len(sub)), 'n_cells':int(sub['cell_idx'].nunique()),
            'n_pts': int(sub['eval_n_pts'].sum()),
            'macro_rmse': round(float(sub['rmse'].mean()), 4),
            'median_rmse': round(float(sub['rmse'].median()), 4),
            'pooled_rmse': round(float(math.sqrt(sub['sse'].sum() / max(sub['eval_n_pts'].sum(), 1))), 4),
            'mid_3_25_rmse': round(float(sub['mid_rmse'].dropna().mean()), 4) if sub['mid_rmse'].notna().any() else None,
            'deep_50m_rmse': round(float(sub['deep_rmse'].dropna().mean()), 4) if sub['deep_rmse'].notna().any() else None,
            'bias': round(float(sub['bias'].mean()), 4),
            'zth_mae_m': round(float(sub['zth_mae'].dropna().mean()), 4) if sub['zth_mae'].notna().any() else None,
            'zth_hit1_pct': round(100.0 * float(sub['zth_hit1'].dropna().mean()), 2) if sub['zth_hit1'].notna().any() else None,
            'zth_hit2_pct': round(100.0 * float(sub['zth_hit2'].dropna().mean()), 2) if sub['zth_hit2'].notna().any() else None,
            'fwhm_mae_m': round(float(sub['fwhm_mae'].dropna().mean()), 4) if sub['fwhm_mae'].notna().any() else None,
            'grad_mae_C_m': round(float(sub['grad_mae'].dropna().mean()), 4) if sub['grad_mae'].notna().any() else None,
            'strat_F1': round(2.0 * tp / max(1, 2 * tp + fp + fn), 4),
            'turn_strict': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st_s.items()},
            'turn_broad': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st_b.items()},
        }

    eligible_winter = gdf.loc[gdf["tier4a_winter_inv"].astype(bool),"group"]
    inv_tp,inv_fp,inv_fn,inv_sign_ok,inv_sign_tot = np.asarray(
        [winter[int(g)] for g in eligible_winter],dtype=int).reshape(-1,5).sum(0).tolist()
    summary = {
        'all_eval_groups': agg_tier(gdf, ev_s_df, ev_b_df),
        'tier1_temp': agg_tier(gdf[gdf['tier1_temp']], ev_s_df, ev_b_df),
        'tier1b_multiyear': agg_tier(gdf[gdf['tier1b_multiyear']], ev_s_df, ev_b_df),
        'tier2_thermocline': agg_tier(gdf[gdf['tier2_thermocline']], ev_s_df, ev_b_df),
        'tier3a_turn_strict': agg_tier(gdf[gdf['tier3a_turn_strict']], ev_s_df, ev_b_df),
        'tier3b_turn_multi': agg_tier(gdf[gdf['tier3b_turn_multi']], ev_s_df, ev_b_df),
        'tier3c_turn_broad': agg_tier(gdf[gdf['tier3c_turn_broad']], ev_s_df, ev_b_df),
        'tier4a_winter_inv': {
            **agg_tier(gdf[gdf['tier4a_winter_inv']], ev_s_df, ev_b_df),
            'inv_tp':inv_tp,'inv_fp':inv_fp,'inv_fn':inv_fn,
            'inv_F1': round(2.0 * inv_tp / max(1, 2 * inv_tp + inv_fp + inv_fn), 4),
            'inv_4C_sign_acc_pct': round(100.0 * inv_sign_ok / max(1, inv_sign_tot), 2),
        },
        'tier4b_deep30m': agg_tier(gdf[gdf['tier4b_deep30m']], ev_s_df, ev_b_df),
        'tier4c_south_hem': agg_tier(gdf[gdf['tier4c_south_hem']], ev_s_df, ev_b_df),
        'tier4d_saline': agg_tier(gdf[gdf['tier4d_saline']], ev_s_df, ev_b_df),
        'tier4e_reservoir': agg_tier(gdf[gdf['tier4e_reservoir']], ev_s_df, ev_b_df),
        'eval_sec': round(time.time() - t0, 2),
    }
    return summary, (gdf if return_per_group else None)


