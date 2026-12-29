# Disjoint calibration and spatial transfer

This is a **development experiment on released outcomes**. The earlier [Frontier](FRONTIER_RESULTS.md) comparison stays fixed. This experiment asks whether a model can infer the value of a proposed pattern on independent trajectories after the proposal has been trained. It can help prevent confident continuation in the wrong direction. It cannot by itself supply a missing direction.

## The query

Fit a signed pattern on a simulation sample. Freeze its weights at each clock. On disjoint fields form the conditional directional derivative of centered RMS as in [Frontier](FRONTIER_METHOD.md). Calibration is trained on the derivative at zero and twelve positive radii, with no access to fitted hidden features. Inputs are geometry, clock and summaries of the actual 75 paid measurements, stationary and temporal differences, and the proposal. Synthetic inner labels are used only as responses. The onset of positive derivative gives a clipped decision to stop. All fixed-purchase replays use Even. Calibration consumes additional samples and compute, which prohibits using this screen as an equal-cost victory over an uncalibrated model.

The seven conditions are SplitRoot, squared derivative regression (SignedRoot), direct risk minimization (DirectGain), separate pair-of-slopes and remaining-band gains (TwoBand), training to match only energy (LogRatio), constant gain (Constant), and slope estimation after removing the proposed pattern's five summary features and two band norms (NoScale). The constant and direct variants are trained through centered RMS differences. They share a floor on the denominator. The split derivative head uses a clipped piecewise-linear inverse. The tests use the real, unmodified outputs from every case.

## Training banks and clocks

* The [wide-grid bank](disjoint_source.py) contains eight simulation groups on a periodic 256 × 256 grid. For each of the four roles there are 10,240 independent fields, with 20 windows and three distances per field. Each role has 614,400 rows. Fields used in fitting, calibration, acquisition and diagnostic scoring have separate seeds. The acquisition bank is reserved for later experiments.
* [Fit](disjoint_fit.py) eight readers on one wide-grid purchase per row. Capture a checkpoint at 65 seconds and another at 12,288 updates. [Evaluate](disjoint_check.py) seven calibrators on each checkpoint of two proposals. All calibration heads run for 12 seconds and 8,192 updates on one trajectory, using the clock corresponding to the frozen proposal. This gives 64 proposals and 224 calibrators. The first attempt at the calibration stage stopped before checkpointing due to a missing directory. The rerun includes all arms from fresh calibration processes.
* [Replay the stronger proposals](frozen_check.py) FullSlope, Chord and PlainHead from the Frontier reader bank. Compare the same seven calibration heads fitted on the separate Mixed and Wide banks, under the same per-head budgets. The Mixed bank is the stage 1 simulation bank of Frontier. The Wide bank is the disjoint stage 1 population above. This gives 672 additional calibration fits. Previous reader weights are reused, with no refit on released outcomes.
* The shared score below weights acoustics, transport and convection equally. The three acoustic panels share the acoustic weight. The tests rely on the same inspected Frontier data, so all findings are exploratory.


## Released estimates at distance 14

Each cell reports mean centered error relative to a zero prediction, using the mean of the per-seed panel ratios. Smaller is better. Every entry uses the same Even purchase. “Wide fit” refers to a new initial reader. For the other five rows the initial reader is exactly the same Frontier FullSlope checkpoint at each clock.

| Proposal | Calibration population | Adjustment | Seconds | Updates |
| --- | --- | --- | ---: | ---: |
| SelfScale, wide fit | None | None | 0.986163 | 0.980503 |
| SelfScale, wide fit | Wide | SplitRoot | 0.981834 | 0.979512 |
| FullSlope | None | None | 0.976806 | 0.978081 |
| FullSlope | Mixed | SplitRoot | 0.974525 | 0.976243 |
| FullSlope | Wide | SplitRoot | 0.973530 | 0.975562 |
| FullSlope | Wide | NoScale | 0.973516 | 0.975676 |
| FullSlope | Wide | TwoBand | 0.973836 | 0.975680 |

* [Wide proposals](report/disjoint/dchk55b/scores.csv) · [Checksum and split](report/disjoint/dchk55b/summary.json)
* [Fixed mixed-source proposals](report/disjoint/fcheck55a/scores.csv) · [Checksum](report/disjoint/fcheck55a/summary.json)

The Mixed SplitRoot adjustment to FullSlope lowers the error on each of the five panels at both clocks. At the time checkpoint its Maze error is still 1.00437, down from 1.01259. Plume is approximately unchanged in practical terms at 1.00007. On Wide, the apparent gains depend on the panel. In the update comparison Jump rises from 0.93906 to 0.94232 and Scatter from 0.95737 to 0.95973. A single aggregate improvement does not establish that those two systems benefited.

Removing the amplitude summaries gives similar results. Thus these scores support testing a separate fit for the magnitude of a frozen proposal. They give weak support to the specific hypothesis that the proposal statistics themselves are important. The nearest controls often differ by less than 0.0002. No selection-adjusted uncertainty is claimed for this search. A fair follow-up must charge the extra feature generation and calibration against each proposed reader's time, and allow competitors the full combined budget.

## Replaying the diagnostic

From the repository root, let ROOT contain the completed directories in [Frontier](FRONTIER_RUN.md). One process runs on each GPU with slot S from 0 through 7. Set CUDA_VISIBLE_DEVICES to that one GPU. Use sibling output directories on shared storage, one CPU thread per process, and wait for all eight jobs before moving down a stage.

```sh
mkdir -p "$ROOT/src55a" "$ROOT/lead55a" "$ROOT/dchk55b" "$ROOT/fcheck55a"
python -Bu -m reach53.disjoint_source "$ROOT/src55a" "$S" >"$ROOT/src55a/lane$S.log" 2>&1
python -Bu -m reach53.disjoint_fit "$ROOT/lead55a" "$S" "$ROOT/src55a" >"$ROOT/lead55a/lane$S.log" 2>&1
python -Bu -m reach53.disjoint_check "$ROOT/dchk55b" "$S" "$ROOT"
python -Bu -m reach53.frozen_check "$ROOT/fcheck55a" "$S" "$ROOT"
```

For the two check stages, replace the quoted slot argument by collect once per stage after all eight outputs are complete. Training requires the eight wide-grid workers and the earlier banks described above.
