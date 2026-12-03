"""Merge the selective v3.1 rerun with the v3.0 archive and repeat paired inference."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from benchmarks.common_bench import paired_bootstrap_systems, tail_rmse
from run_local_icml_benchmarks import FULL_PRIOR_CONTROLS, ROOT, digest


RESULTS = ROOT / "results"
UPDATED = ("CoReNO", "Abl_wo_SupportGate", "Abl_wo_HystGate", "Abl_wo_Warp",
           "Abl_wo_Proto", "Abl_wo_OrthoProj", "Abl_StaticDistGate")
FULL_INPUT = ["FNO_PriorResidual", "DeepONet_PriorResidual", "TCN_PriorResidual", *FULL_PRIOR_CONTROLS]
CONTROLS = [*FULL_INPUT[:3], "APHYNITY_Hybrid", "ProbConserv_LearnedMean", "Localized_FNO", *FULL_PRIOR_CONTROLS]
V30 = "CoReNO_v3.0"
V2 = "CoReNO_v2_StaticGate"
N_BOOT = 10_000


def load_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["status"] != "complete":
        raise ValueError(f"Unfinished report: {path}")
    return report


def cache_diagnostics(cache):
    ds = torch.load(cache, map_location="cpu", weights_only=False)
    systems = {}
    for split in ("id", "ood"):
        data = ds["test_" + split]
        error = data["phys_grid"][..., 0].astype("f8") - data["u_true"].astype("f8")
        rmse = np.sqrt(np.mean(error**2, axis=(1, 2))).tolist()
        for estimator in ("ensemble", "single"):
            systems[f"{split}_{estimator}"] = rmse
    train = np.asarray(ds["train"]["phys_hyst"], dtype="f8").reshape(-1, ds["meta"]["hyst_dim"])
    mu, sd = train.mean(0), train.std(0)
    scale = np.where(sd > 1e-4, np.maximum(sd, .25), 1.)
    ood = np.asarray(ds["test_ood"]["phys_hyst"], dtype="f8").reshape(-1, len(mu))
    abs_z = np.abs((ood-mu)/scale)
    audit = dict(train_mean=mu.tolist(), train_scale=scale.tolist(),
                 ood_profiles=len(ood), ood_abs_z_max=abs_z.max(0).tolist(),
                 ood_count_over_six=(abs_z>6).sum(0).tolist())
    return systems, audit


def paired_tails(ours, rivals, rng):
    """Resample paired systems, then reselect each model's worst decile per draw."""
    n = len(ours)
    tail = max(1, math.ceil(n / 10))
    tail_mean = lambda x, axis: np.take(np.sort(x, axis=axis), range(n-tail, n), axis=axis).mean(axis)
    delta = tail_mean(ours, 0) - tail_mean(rivals, 0)
    draws = []
    for start in range(0, N_BOOT, 250):
        indices = rng.integers(n, size=(min(250, N_BOOT-start), n))
        draws.append(tail_mean(ours[indices], 1)[:, None] - tail_mean(rivals[indices], 1))
    bounds = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).T
    return [dict(delta=float(d), ci95=ci.tolist(), tail_systems=tail) for d, ci in zip(delta, bounds)]


def simultaneous_intervals(benchmarks, comparisons):
    """One shared system draw per task and replicate, one critical value for the family."""
    rng = np.random.default_rng(2026)
    max_t = np.zeros(N_BOOT)
    estimates = {}
    for task, bench in benchmarks.items():
        systems = bench["system_rmse"]
        ours = np.asarray(systems["CoReNO"]["ood_ensemble"])
        differences = ours[:, None] - np.stack([systems[m]["ood_ensemble"] for m in comparisons], axis=1)
        mean = differences.mean(0)
        se = differences.std(0, ddof=1) / np.sqrt(len(ours))
        estimates[task] = mean, se
        for start in range(0, N_BOOT, 250):
            stop = min(start+250, N_BOOT)
            draw = rng.integers(len(ours), size=(stop-start, len(ours)))
            centered = differences[draw].mean(1) - mean
            t = np.divide(centered, se, where=se>0, out=np.zeros_like(centered))
            max_t[start:stop] = np.maximum(max_t[start:stop], np.abs(t).max(1))
    critical = float(np.quantile(max_t, .95))
    intervals = {
        task: {model: dict(delta=float(d), ci95=[float(d-critical*s), float(d+critical*s)])
               for model, d, s in zip(comparisons, mean, se)}
        for task, (mean, se) in estimates.items()
    }
    return dict(estimand="v3.1 minus comparator, OOD ensemble mean system RMSE",
                comparisons=list(comparisons), family_size=len(comparisons)*len(benchmarks),
                method="centered paired system bootstrap, fixed-SE max absolute t",
                n_resamples=N_BOOT, seed=2026, critical_value=critical, intervals=intervals)


def merge_benchmark(name, old, new):
    cache = ROOT / "cache" / "v3" / (name+".pt")
    assert new["meta"] == old["meta"] and digest(cache) == old["meta"]["data_sha256"]
    assert set(new["system_rmse"]) == set(UPDATED)
    for split in ("id_ens3", "ood_ens3"):
        for key, value in old["models"]["PurePhysics"][split].items():
            assert new["models"]["PurePhysics"][split][key] == value
    models = {**old["models"], V30:old["models"]["CoReNO"], **new["models"]}
    pure_errors, hyst_audit = cache_diagnostics(cache)
    systems = {**old["system_rmse"], V30:old["system_rmse"]["CoReNO"],
               **new["system_rmse"], "PurePhysics":pure_errors}
    assert set(systems) == set(models)
    for model, data in systems.items():
        row = models[model]
        if model != "PurePhysics":
            assert set(row["per_seed"]) == set(row["validation"]) == {"13", "29", "47"}
        for split in ("id", "ood"):
            values = np.asarray(data[split+"_ensemble"])
            assert values.shape == (50,) and np.isfinite(values).all()
            metrics = row[split+"_ens3"]
            np.testing.assert_allclose(values.mean(), metrics["rmse"], atol=.000051, rtol=0)
            for key, value in tail_rmse(values).items():
                np.testing.assert_allclose(value, metrics[key], atol=1e-10, rtol=0)
    bench = dict(meta=new["meta"], models=models, system_rmse=systems, hyst_feature_audit=hyst_audit,
                 CoReNO_mean_lambda=new["CoReNO_mean_lambda"], elapsed_min=new["elapsed_min"])
    comparisons = [m for m in models if m != "CoReNO"]
    for tag, estimator in (("ens3", "ensemble"), ("s13", "single")):
        paired = {m:{} for m in comparisons}
        tails = {}
        for split in ("id", "ood"):
            key = split+"_"+estimator
            ours = np.asarray(systems["CoReNO"][key])
            rivals = np.stack([systems[m][key] for m in comparisons], axis=1)
            for i, model in enumerate(comparisons):
                paired[model][split+"_rmse"] = paired_bootstrap_systems(ours, rivals[:, i])
            tails[split] = dict(zip(comparisons, paired_tails(ours, rivals, np.random.default_rng(2026))))
        bench["bootstrap_vs_CoReNO_"+tag] = paired
        bench["cvar10_paired_"+tag] = tails
    bench["ood_cvar10_paired_pointwise"] = bench["cvar10_paired_ens3"]["ood"]
    return bench


def comparison_markdown(report):
    lines = ["# CoRe-NO v3.1 本地三基准", "",
             "每个新模型在种子 13、29、47 下各训练 1,000 步，批量 128、宽度 96。每个划分含 50 个测试系统。三个种子的预测场先取平均，再算各系统 RMSE。P95 是系统 RMSE 的 95% 分位数，CVaR10 是最差 5 个系统的均值。v2 使用相同 v3 数据协议下复跑的静态门版本。", "",
             "按每项任务的 OOD 平均 RMSE 选择最佳对照。全先验组含六个接收先验场与滞回量的模型，九项历史对照还含 APHYNITY_Hybrid 等。两组胜者不同时分别列出。以下 Δ 为 v3.1 减该行模型的 OOD RMSE。基线行用三任务 × 九对照的同步区间，版本行用覆盖全部模型与历史 v3.0 的同步区间。", "",
             "| 基准 | 模型 | ID RMSE | OOD RMSE | OOD P95 | OOD CVaR10 | Front MAE | Collapse F1 | Event F1 | liqF1 | Δ OOD［同步 95% CI］ |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    version_labels = {"CoReNO":"v3.1", V30:"v3.0", V2:"v2"}
    for name, bench in report["benchmarks"].items():
        rows = bench["models"]
        score = lambda m: rows[m]["ood_ens3"]["rmse"]
        best_full = min(FULL_INPUT, key=score)
        best_all = min(CONTROLS, key=score)
        for model in dict.fromkeys(["CoReNO", V30, V2, best_full, best_all]):
            row = rows[model]
            o = row["ood_ens3"]
            delta = "参照"
            if model != "CoReNO":
                family = "ood_simultaneous_inference" if model in CONTROLS else "ood_all_model_simultaneous_inference"
                pair = report[family]["intervals"][name][model]
                a, b = pair["ci95"]
                delta = f"{pair['delta']:+.4f} ［{a:+.4f}, {b:+.4f}］"
            liq = f"{o['phase_iface_exist_F1']:.3f}" if "phase_iface_exist_F1" in o else "—"
            label = version_labels.get(model, model)
            lines.append(f"| {name.split('_')[0]} | {label} | {row['id_ens3']['rmse']:.4f} | {o['rmse']:.4f} | "
                         f"{o['p95_rmse']:.4f} | {o['cvar10_rmse']:.4f} | {o['front_mae']:.4f} | "
                         f"{o['collapse_F1']:.3f} | {o['event_F1']:.3f} | {liq} | {delta} |")
    lines += ["", "Front MAE、Collapse F1、Event F1、liqF1 均取 OOD。Stefan 的 liqF1 沿用存档中液相分数 0.5 界面存在性的 F1。新评测另算逐网格液态 F1（T > 0），保存在 liquid_point_F1。旧报告缺少用于还原逐网格指标的预测场。",
              "", "全先验基线沿用 v3.0 原始滞回输入与各自的解码器。v3.1 用训练折拟合滞回标准化，初始振幅下界 0.5，作用量系数 0.015。验证集选择检查点和风险门系数。三项变更联用，本轮估计它们的合并效果。已观察过的测试集用于同协议回顾比较，独立外部验证仍有必要。",
              "", "## 单开关消融的集成 RMSE（ID / OOD）", "",
              "| 模型 | Bench1 | Bench2 | Bench3 |", "|---|---:|---:|---:|"]
    for model in UPDATED:
        metrics = [b["models"][model] for b in report["benchmarks"].values()]
        lines.append("| " + model + " | " + " | ".join(
            f"{m['id_ens3']['rmse']:.4f} / {m['ood_ens3']['rmse']:.4f}" for m in metrics) + " |")
    floors = []
    for name, b in report["benchmarks"].items():
        values = b["models"]["CoReNO"]["validation"]
        floors.append(name.split("_")[0] + " 为 " + " / ".join(f"{values[str(seed)]['a_floor']:.3f}" for seed in report["seeds"]))
    lines += ["", "各主模型验证检查点的振幅下界按种子 13、29、47 排列，" + "，".join(floors) + "。"]
    audit = report["benchmarks"]["Bench1_ForcedConvDiff"]["hyst_feature_audit"]
    lines += ["", f"Bench1 的六个滞回通道中，绝对标准化偏差超过 6 的只有五步表温变化这一通道，"
              f"共 {audit['ood_count_over_six'][3]} / {audit['ood_profiles']} 条 OOD 剖面，最大值 {audit['ood_abs_z_max'][3]:.2f}。"
              "生成器的六个通道由稳定度、表温变化、风功率和柱温差构成。仅凭这组数据无法把坍塌识别退化归因于普遍的特征爆炸。",
              "", "区间固定三个已训练种子，按系统配对重采样 10,000 次。相同任务内的所有模型共用一次系统抽样。JSON 包含 ID/OOD、种子 13 与三种子集成的逐项 RMSE 和 CVaR10 差值区间，以及两组 OOD 同步区间。[完整报告](local_3benchmarks_v31_report.json)"]
    return "\n".join(lines)+"\n"


def main():
    old_path = RESULTS / "local_3benchmarks_v3_report.json"
    run_path = RESULTS / "local_3benchmarks_subset_v31_report.json"
    old, new = load_report(old_path), load_report(run_path)
    assert old["seeds"] == [13,29,47] and old["steps"] == 1000
    for key in ("seeds","steps","width","batch_size","lr","gate","device","torch_version","cuda_version"):
        assert old[key] == new[key], key
    assert set(new["models"]) == set(UPDATED) and old["benchmarks"].keys() == new["benchmarks"].keys()
    report = dict(new, protocol="v3", revision="v3.1", models=[*old["models"], V30])
    report["provenance"] = dict(v30_archive=old_path.name, v30_sha256=digest(old_path),
                                fresh_batch=run_path.name, fresh_batch_sha256=digest(run_path),
                                analysis_sha256=digest(__file__), retrained_models=list(UPDATED),
                                archived_models=[m for m in old["models"] if m not in UPDATED]+[V30],
                                timing="Elapsed time covers the v3.1 training batch only",
                                hyst_preprocessing="v3.1 train-fold standardization and smooth bound; archived full-prior baselines use raw phys_hyst",
                                lambda_act=.015, initial_a_floor=.5)
    report["benchmarks"] = {task:merge_benchmark(task, row, new["benchmarks"][task])
                            for task, row in old["benchmarks"].items()}
    report["ood_simultaneous_inference"] = simultaneous_intervals(report["benchmarks"], CONTROLS)
    all_comparisons = [m for m in [*report["models"], "PurePhysics"] if m != "CoReNO"]
    report["ood_all_model_simultaneous_inference"] = simultaneous_intervals(report["benchmarks"], all_comparisons)
    out = RESULTS / "local_3benchmarks_v31_report.json"
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out)
    (RESULTS / "local_3benchmarks_v31_comparison_zh.md").write_text(comparison_markdown(report), encoding="utf-8")
    print(f"{len(UPDATED)*3*3} fits, {len(report['benchmarks'])} benchmarks, {out}")


if __name__ == "__main__":
    main()
