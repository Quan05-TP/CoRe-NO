"""Validate the measured matrix, then append its tables to the theory document."""
import hashlib
import json
import math
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
results = root / "results"
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
main = read(results / "local_3benchmarks_v3_report.json")
quick = read(results / "local_3benchmarks_quick_v3_report.json")
history = read(results / "local_3benchmarks_v2_report.json")
fingerprints = read(Path(tempfile.gettempdir()) / "coreno_history_sha256.json")
for name, before in fingerprints.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == before, name
assert len(fingerprints) == 125
assert main["status"] == quick["status"] == "complete"
assert main["steps"] == history["steps"] == 1000 and quick["steps"] == 128
assert main["seeds"] == quick["seeds"] == [13, 29, 47]
assert len(main["models"]) == 22 and len(quick["models"]) == 11
for name, digest in main["source_sha256"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name

controls = ["FNO_PriorResidual", "DeepONet_PriorResidual", "TCN_PriorResidual",
            "APHYNITY_Hybrid", "ProbConserv_LearnedMean", "Localized_FNO",
            "Localized_FNO_PriorResidual", "APHYNITY_FullPrior", "ProbConserv_FullPriorLearnedMean"]
ablations = ["CoReNO", "Abl_StaticDistGate", "Abl_wo_SupportGate", "Abl_wo_OrthoProj",
             "Abl_wo_Warp", "Abl_wo_Proto", "Abl_wo_HystGate", "Abl_wo_Physics", "CoReNO_v2_StaticGate"]
titles = ["Bench1 对流扩散", "Bench2 Stefan", "Bench3 强迫 Burgers"]
tasks = list(main["benchmarks"])
assert tasks == ["Bench1_ForcedConvDiff", "Bench2_TwoPhaseStefan", "Bench3_ForcedBurgers"]
def stat(task, name, key="rmse", split="ood"):
    return main["benchmarks"][task]["models"][name][split + "_ens3"][key]
def fmt(value):
    return f"{value:.4f}"
def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"]*len(header)) + "|"]
    lines.extend("| " + " | ".join(map(str,row)) + " |" for row in rows)
    return "\n".join(lines)
def interval(xs):
    return "[" + ", ".join(f"{x:+.4f}" for x in xs) + "]"
for report in (main,quick):
    for task, bench in report["benchmarks"].items():
        assert set(bench["models"]) == set(report["models"]) | {"PurePhysics"}
        assert hashlib.sha256((root / "cache/v3" / (task+".pt")).read_bytes()).hexdigest() == bench["meta"]["data_sha256"]
        for name in report["models"]:
            model = bench["models"][name]
            assert set(model["per_seed"]) == set(model["validation"]) == {"13","29","47"}
            assert model["elapsed_sec"] > 0
            for split in ("id","ood"):
                values = sorted(bench["system_rmse"][name][split+"_ensemble"])
                tail = math.ceil(len(values)/10)
                assert len(values)==50 and abs(sum(values)/len(values)-model[split+"_ens3"]["rmse"]) < .000051
                assert abs(sum(values[-tail:])/tail - model[split+"_ens3"]["cvar10_rmse"]) < .000051
                for seed_metrics in model["per_seed"].values():
                    assert all(math.isfinite(seed_metrics[split][key]) for key in ("rmse","p95_rmse","cvar10_rmse"))
            if name == "CoReNO" and report is main:
                for val in model["validation"].values():
                    assert len(val["candidates"]) == 9 and val["validation_mse_after"] <= val["validation_mse_before"] + 1e-10

heading = "## RTX 4060 三基准正式对照"
lines = [heading]
lines.append(f"每个模型使用相同的 13、29、47 三个种子、1,000 次参数更新、批量 128 与宽度 96。22 个神经模型在三个任务上共完成 198 次拟合，另评估物理先验。先逐点平均三个预测场，再算各系统 RMSE，最后对系统等权平均。P95 取 50 个系统的经验 95% 分位数，CVaR10 取误差最大的 5 个系统均值。主运行累计 {main['total_elapsed_sec']:.2f} 秒，其中三个补充对照的 {main['execution_batches'][1]['elapsed_sec']:.2f} 秒与主运行重叠。所有比较使用同一划分和数据摘要。检查点和门控系数均由验证折选定。[逐种子结果、校准及运行谱系](results/local_3benchmarks_v3_report.json)")
rows = []
for task,title in zip(tasks,titles):
    best = min(controls, key=lambda k:stat(task,k))
    ci = main["ood_simultaneous_inference"]["intervals"][task][best]
    rows.append([title, fmt(stat(task,"CoReNO",split="id")),fmt(stat(task,"CoReNO")),
                 fmt(history["benchmarks"][task]["models"]["CoReNO"]["ood_ens3"]["rmse"]),
                 fmt(stat(task,"CoReNO_v2_StaticGate")),best,fmt(stat(task,best)),f"{ci['delta']:+.4f}",interval(ci["ci95"])])
lines.append(table(["任务","v3 ID","v3 OOD","v2 存档 OOD","v2 重跑 OOD","九项对照中 OOD 最低者","对照 OOD","v3 减对照","同时 95% 区间"],rows))
lines.append("上表按每个任务的实测点估计选出对照。区间采用 10,000 次同任务内配对系统重采样，以 3 个任务 × 9 个对照的最大绝对标准化差校正筛选。区间描述这批训练种子集成后的系统不确定性。历史盲审已经讨论过同一测试分布，此次复现实验不能替代一项新招募的盲测。")
lines.append("### 完整先验对照与尾部误差")
lines.append("每格依次为 OOD 平均 RMSE、P95、CVaR10。三个全先验变体另外接收完整先验场与滞回信息，在支持原生初值的任务上也暴露初值通道。")
lines.append(table(["模型",*titles], [[m,*[" / ".join(fmt(stat(t,m,k)) for k in ("rmse","p95_rmse","cvar10_rmse")) for t in tasks]] for m in ["CoReNO",*controls]]))
lines.append("### 单开关消融")
lines.append(table(["模型的 OOD RMSE",*titles],[[m,*[fmt(stat(t,m)) for t in tasks]] for m in ablations]))
lines.append("对同预算 v2，v3 在对流扩散和 Stefan 上的改善分别为 0.1295 和 0.2894，逐项配对 95% 区间均排除零。强迫 Burgers 上的改善仅 0.0011，区间跨零。JS 门在 Stefan 的所有 50 个系统上都优于同主干的静态距离门，但三个任务的无门控模型都有更低的平均 OOD 误差。强迫 Burgers 上，回拉相对关闭变形降低 0.0081，正交分解相对关闭投影升高 0.0103。对流扩散上，关闭滞回幅度门使所有 50 个系统的误差下降，平均降低 0.1915。这些是固定训练预算与划分上的单开关结果。")
rows = []
for t,title in zip(tasks,titles):
    bench=main["benchmarks"][t]
    row=bench["models"]["CoReNO"]
    g=bench["CoReNO_mean_lambda"]
    best=min(controls,key=lambda k:stat(t,k))
    tail=bench["ood_cvar10_paired_pointwise"][best]
    rows.append([title,fmt(row["ood_single_mean_std"]["rmse"]["mean"])+" ± "+fmt(row["ood_single_mean_std"]["rmse"]["std"]),
                 f"{g['id']:.4f} / {g['ood']:.4f}", f"{tail['delta']:+.4f}",interval(tail["ci95"])])
lines.append(table(["任务","v3 单种子 OOD 均值 ± 标准差","种子 13 平均 λ，ID / OOD","对同一最佳均值对照的 CVaR10 差","逐项配对 95% 区间"],rows))
lines.append("### Stefan 界面与焓")
keys=["phase_iface_exist_F1","phase_iface_mae","enthalpy_density_rmse","column_enthalpy_mae"]
lines.append(table(["OOD 模型","界面存在 F1","界面位置 MAE","焓密度 RMSE","柱焓 MAE"],
                  [[m,*[fmt(stat(tasks[1],m,k)) for k in keys]] for m in ["CoReNO",*controls]]))
lines.append(f"另一次 128 步快速实验在相同三个种子上完成 99 次拟合，耗时 {quick['total_elapsed_sec']:.2f} 秒。快速实验固定门控系数。正式实验记录每个种子的九组验证候选风险。[快速实验](results/local_3benchmarks_quick_v3_report.json)")
lines.append("核心契约与 HDF5 协议测试通过 4 项，Lake 测试通过 6 项。测试覆盖极端 bf16 logits、连续样条与逆映射、fp64 开闭通量、风险极限、禁用逆温支路的梯度和输出、真实读取的模拟 1024 点 HDF5 场、实体隔离、解析深度积分，以及把无真实事件湖的误报计入全湖翻转 F1 的聚簇区间。125 个既有归档文件的 SHA-256 与执行前一致。官方 PDEBench 与 Lake 的全量模型分数留待真实数据训练。[核心测试日志](results/test_coreno_invariants_v3.log) · [Lake 测试日志](results/test_lake_suite_locally_v3.log)")
path = root / "THEORY_AND_DESIGN.md"
prefix = path.read_text(encoding="utf-8").split("\n"+heading)[0]
path.write_text(prefix.rstrip()+"\n\n" + "\n\n".join(lines)+"\n",encoding="utf-8")
print("Verified 198 full fits, 99 quick fits, system metrics, provenance, and 125 historical digests.")
print("\n\n".join(lines))

