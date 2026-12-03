"""Fit split-specific OOF lake priors and record every eligible and selected group."""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

BIG_DIR = Path("/root/autodl-tmp/lake_long_20261125")
UNI_DIR = Path("/root/autodl-tmp/thermomix_unified_13k_20261129")
V2_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BIG_DIR / "libs"))
sys.path.insert(0, str(BIG_DIR))
sys.path.insert(0, str(UNI_DIR / "scripts"))

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lake_benchmark_v2.nested import plan, manifest, validate, LOCO
from lake_benchmark_v2.common_lake_v2 import START_DAY
from lake_benchmark_v2.evaluate import evaluate_predictions_all_tiers
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_causal_lake_props(bench, forcing_raw8: np.ndarray):
    """Use fixed spin-up references independent of observation date."""
    from stage1_pde_v5_oof import build_lake_props_tensors
    props = build_lake_props_tensors(bench, forcing_raw8)
    # Fixed freshwater reference conditions are available even for the earliest casts.
    props["T_clim"] = torch.full_like(props["T_clim"], 4.)
    props["T_p10"] = torch.zeros_like(props["T_p10"])
    return props


def extract_true_pde_params(mdl) -> dict:
    """Exact logging matching step_day clamps verbatim (ZERO artificial reporting clamp!)."""
    p = mdl.sym_params.detach().cpu().numpy()
    return {
        "c1_wind": round(float(math.exp(max(-3.0, min(2.0, p[0])))), 4),
        "c_ekman": round(float(math.exp(max(-4.5, min(0.5, p[1])))), 4),
        "c_zrel": round(float(math.exp(max(-4.5, min(1.0, p[2])))), 4),
        "a_Ri": round(float(math.exp(max(-2.0, min(5.5, p[3])))), 4),
        "b_Ri": round(float(0.5 + 1.8 / (1.0 + math.exp(-p[4]))), 4),
        "a_asp": round(float(0.35 * math.tanh(p[5])), 4),
        "c2_conv": round(float(math.exp(max(-5.5, min(0.5, p[6])))), 5),
        "a_opt": round(float(0.30 * math.tanh(p[8])), 4),
        "c_sw": round(float(math.exp(max(-0.65, min(0.35, mdl.raw_csw.item())))), 4),
        "b_h": round(float(math.exp(0.55 * math.tanh(mdl.raw_bh.item()))), 4),
        "b_e": round(float(math.exp(0.55 * math.tanh(mdl.raw_be.item()))), 4),
        "t_air_bias": round(float(mdl.t_air_bias.item()), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity_grouped",action="store_true",default=True,help="Physical entity isolation (always enabled in nested_v3)")
    parser.add_argument("--full_nested", action="store_true")
    parser.add_argument("--suites", help="Comma-separated outerN or LOCO suite names")
    args = parser.parse_args()
    suites = (args.suites.split(",") if args.suites else
              [*(f"outer{f}" for f in (range(5) if args.full_nested else [4])), *LOCO])
    from common_data_eval import build_daily_forcing_14ch,build_group_static_tables
    from stage1_pde_v5_oof import prepare_fit_windows, fit_pde_model, simulate_groups_and_extract
    met = build_daily_forcing_14ch()
    bench, _, _, g_to_idx = build_group_static_tables()
    packed = torch.load(UNI_DIR / "cache" / "all13k_profiles_packed.pt", weights_only=True)
    forc_gpu = torch.tensor(met["pde_raw8"], device=device, dtype=torch.float16)
    props = build_causal_lake_props(bench, met["pde_raw8"])
    groups = bench["group"].to_numpy()
    prof_groups = packed["prof_group"].numpy()
    for suite in suites:
        tr,va,te,inner = plan(bench,suite)
        folder = V2_DIR/"cache"/"nested_v3"/suite
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/"manifest.json"
        # Consumers require a committed manifest; rebuild into a separate directory
        # whenever the prescribed group plan changes.
        if path.exists():
            audit = json.loads(path.read_text())
            validate(bench,suite,audit)
            if all((folder/f).exists() for f in ("grid32.npy","hyst6.npy","obs.npy","full.pt","classical_obs.npy",
                        "PurePhysics.csv","Classical_1D_PDE.csv",*(f"inner{i}.pt" for i in range(4)))):
                continue
        audit = manifest(bench,suite)
        grid = np.full((len(prof_groups),32,4),np.nan,np.float16)
        hyst = np.full((len(prof_groups),6),np.nan,np.float16)
        obs = np.full(len(packed["temp"]),np.nan,np.float32)
        def fit(fit_mask,predict_mask,label,mode,seed):
            wins = prepare_fit_windows(fit_mask,bench,packed,g_to_idx,max_lakes=384,seed=seed)
            selected = sorted({int(groups[win[0]]) for win in wins})
            assert selected and set(selected)<=set(groups[fit_mask])
            assert not set(selected)&set(groups[predict_mask])
            torch.manual_seed(seed)
            mdl = fit_pde_model(mode,wins,props,forc_gpu,n_steps=40,lr=.06,batch_lakes=256,tag=suite+"_"+label)
            torch.save({"state_dict":mdl.state_dict(),"stage1_fit_groups":selected,
                        "parameters":extract_true_pde_params(mdl) if mode=="symbolic_v5" else {}},folder/(label+".pt"))
            ext = simulate_groups_and_extract(mdl,predict_mask,bench,packed,g_to_idx,props,forc_gpu,
                                              extract_grid_and_hyst=mode=="symbolic_v5")
            return selected,ext
        for i in range(5):
            fit_mask,pm = (tr & (inner!=i),inner==i) if i<4 else (tr,va|te)
            record = audit["inner"][i] if i<4 else audit
            record["stage1_fit_groups"],ext = fit(fit_mask,pm,f"inner{i}" if i<4 else "full","symbolic_v5",123+i)
            pi = ext["prof_idx"]
            np.testing.assert_array_equal(np.sort(pi), np.flatnonzero(np.isin(prof_groups,groups[pm])))
            assert np.isnan(obs[ext["obs_idx"]]).all()
            grid[pi],hyst[pi],obs[ext["obs_idx"]] = ext["grid32"],ext["hyst6"],ext["obs_pred"]
        early = packed["prof_day"].numpy()<START_DAY
        early_obs = np.repeat(early,(packed["prof_ends"]-packed["prof_starts"]).numpy())
        # The external extractor clamps pre-record dates to day zero. Replace
        # those values by a fixed, unstratified freshwater reference.
        grid[early] = 0
        grid[early,:,0] = 4./20
        hyst[early] = 0
        obs[early_obs] = 4.
        audit["pre_weather_reference_profiles"] = int((early & np.isin(prof_groups,groups[tr|va|te])).sum())
        validate(bench,suite,audit)
        eligible = np.isin(prof_groups,groups[tr|va|te])
        assert np.isfinite(grid[eligible]).all() and np.isfinite(hyst[eligible]).all()
        assert np.isfinite(obs[np.repeat(eligible, (packed["prof_ends"]-packed["prof_starts"]).numpy())]).all()
        audit["classical_fit_groups"],ext = fit(tr,te,"classical","classical",127)
        classical = np.full_like(obs,np.nan)
        classical[ext["obs_idx"]] = ext["obs_pred"]
        classical[early_obs] = 4.
        for name,arr in (("grid32",grid),("hyst6",hyst),("obs",obs),("classical_obs",classical)):
            np.save(folder/(name+".npy"),arr)
        audit["steps"] = 40
        audit["metrics"] = {}
        for name,values in (("PurePhysics",obs),("Classical_1D_PDE",classical)):
            audit["metrics"][name],table = evaluate_predictions_all_tiers(values,packed,bench,g_to_idx,te)
            table.to_csv(folder/(name+".csv"),index=False)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(audit,indent=2))
        tmp.replace(path)
        print("Committed nested prior",suite,flush=True)
    report_dir = V2_DIR/"results"/"lake_v2"/"nested_v32"
    report_dir.mkdir(parents=True,exist_ok=True)
    summary = {name:json.loads((V2_DIR/"cache"/"nested_v3"/name/"manifest.json").read_text())
               for name in suites}
    (report_dir/"stage1_pde_cf_v32_report.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
