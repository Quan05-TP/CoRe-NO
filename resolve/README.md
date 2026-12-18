# 从外部时间序列辨认未来内部响应

**当前结论**　固定外部测点时，尚没有稳定超过每个系统最强对照的算法。保留 Trace、TraceOff、DriftOff、Spectrum 和历史全对照，暂停对 Signed 的大规模参数搜索。本轮交付是可执行的重构与反证实验。共享线性预测器、有限集合求解器及测点优化分别解决有条件的数学问题。没有证据说明已经解决任意未知物理系统的重建。

[研究协议与相关工作](PROTOCOL.md) · [最优性证明和限制](THEORY.md) · [原 H3–H5 报告](../latent/README.md)

## 重新审视已有证据

[H5 Signed](../latent/results/signed5/signed.csv) 相对五种同初始解神经模型平均场 RMSE 降 16.42%、增量降 5.55%。对全部 36 个历史候选中每个系统和指标的最强者，平均场误差升 0.36%、增量升 0.78%，三系统双指标稳定领先数为 0。相对未经学习的 Trace，场误差升 0.081%，增量仅降 0.0081%。[运动诊断](../latent/results/signed5/signed_motion.csv) 中相对零增量的整体均方误差改善分别为 CFD 50.32%、声波 0.27%、对流 0.14%。后两项区间跨零。

[240 次基线训练](../latent/results/H3/compute.csv) 的最佳检查点全部落在更新步数的 11.11%–13.37%。历史流程排除了第 0 步。[新训练入口](fair.py) 给九种同先验方法相同的第 0 步选择机会，并保留八次更新后验证。已在 CPU 检验共同起点及优劣选择，GPU 训练与新评分尚未进行。此前的胜率不受追溯修改。

## 重构后本地回放

使用已经阅卷的 576 条轨迹，未新增超算训练。三个系统均为开发期间熟悉的家族。以下均为探索性结果。正数表示误差降低，负数表示误差升高。跨系统平均为三组相对误差的等权平均。每个单元格按场值 / 演化增量给出百分比。

| 方法与参照 | H3 | H4 | H5 |
|---|---:|---:|---:|
| [有限集合相对七种对照中的最强者](results/contrasts.csv) | −0.92 / −0.29 | −0.35 / −0.31 | −0.79 / −0.92 |
| [线性最坏风险解相对 Trace](results/linear.csv) | −39.90 / −32.22 | −40.18 / −27.62 | −38.69 / −33.89 |
| [更换一个静态测点相对原环](results/sites.csv) | +3.37 / +2.77 | +2.52 / +1.95 | +1.49 / +0.49 |
| [前三帧决策相对原环](results/policy.csv) | +1.60 / +1.98 | +1.45 / +0.92 | +1.59 / +1.12 |
| 前三帧决策相对预定的两帧移动计划 | −0.58 / +0.21 | −0.46 / −0.70 | +0.40 / +0.76 |

- **观测不足的精确例子**　[同观测波动对](results/twins.json) 给出可达到的 RMSE 下界。将一个观测位置移到可辨认符号的地点就能消除这对解的歧义。在 [16 个精确解](results/design.json) 的单点替换任务中，最坏联合均方误差降低 64%。冻结源解码器，改变速度和背景后降低 21.60%，旋转主扰动后升高 32.16%。结果只适用于构造波族。
- **模型失配**　[有限集合](results/support.csv) 最小包围球对实际中点和变化向量的合计命中率只有 8.94%。候选均值的分歧大幅低估了单次目标响应的不确定性。回放中 54.25% 的分量不满足集合内的增益下界。[源校准](results/calibration.csv) 在所有轨迹均退回 Trace，未产生新的预测能力。
- **条件最优**　[线性最坏风险解](results/linear.json) 的上下界差约 1.58×10⁻⁷。该比值衡量对 44 种假设下已知真实协方差的线性解的相对均方风险。数值最优与真实数据领先有显著差距。不能据此断言所有线性方法都会失败。
- **测点决策**　比较 4,275 个单点替换和原布局。按最坏相对风险选择仍保留原环。按均值选择的静态布点从 (15,14) 换到 (19,10)。另在前 45 个数之后才决定后 30 个数的采集位置。H5 上相对原环的 CFD 收益为 4.79% / 3.30%。相对事先固定的两帧移动计划，三批的 18 个逐系统指标均未显示显著正收益。[先验价值上界](results/value.json) 说明在当前代理目标下，单次移动的自适应空间很小。
- 两个布点实验改变了观测内容，只保持 75 个读数和同一解码规则。额外布点计算和移动延迟没有折入训练预算。置信区间来自 10,000 次配对重采样，对流按 26 个物理参数组抽样，其余按轨迹。未作多重比较校正。回放没有跨方法等 FLOP 或总耗时结论。

## Reproduction

Use the repository root with NumPy, SciPy, PyTorch and the [earlier environment](../evolve/README.md). The published H3, H4 and H5 archive hashes are checked against the original files. WORK must contain the earlier raw archives named latent_raw, latent_fourth and latent_fifth, together with the query-only exports latent_public, latent_public4 and latent_public5. See [the original archive generation sequence](../latent/README.md). Raw data are excluded from this repository. Use fresh output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s resolve -t . -p 'test_*.py'
python -B -m latent.crosscheck latent/results
python -B -m resolve.run WORK NEW_PREDICTION_DIR NEW_RESULT_DIR
```

The runner is CPU only. It reproduces all 14 result files. The linear optimizer may warn that a trial step was clipped to the box constraints. Feasible primal and dual values are checked separately. Exact hashes are environment-specific. The [future GPU comparison](fair.py) is deliberately separate. Its entry point takes a public directory, a new weight directory and one seed index from 0 to 7 per single-visible-device process. Its joint selection score differs from the historical field-only score. A full matched GPU rerun, external sparse benchmarks and sealed family transfers remain open.
