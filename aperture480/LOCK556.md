# OADAT paired confirmation protocol

The [machine-readable assignments](paired554_design.json) have SHA-256
`f9ce518712fc731f80606303b61cb0cc405285577e5f8d678dd8f1b4abd7ed9e`.
They are frozen before launching the queues and before opening test references.
This is a prospective, internal protocol within a heavily explored development
study. No independent registry or independent team replication is implied.

## Claims and endpoints

* **Pressure** estimates the initial simulated pressure from one sparse
  measurement. The primary endpoint is the arithmetic mean of per-object
  relative L2 error after clipping to [0,1]. Average over the two arrays, the
  seven conditions in `profiles512.REGIMES` (including clean), and the three
  seeds within each object. All fits are separate. Never average predictions.
  Keep the two additional stresses in `challenge527.EXTRA` separate.
* The primary mechanism contrast compares **separate** with **original** and
  with **pooled**. The former changes the automatic correction and its
  history. The latter tests the specific advantage of separating fitted
  response spaces. The second candidate **combined** must beat **lag** to
  justify the new correction within that architecture and **separate** to
  justify using the larger model. Report all eight arms, including failures.
* For a best-in-panel claim, either candidate must beat every other pressure
  arm under both clocks. Use a single family of all 28 directed candidate vs
  alternative vs clock comparisons with Bonferroni two-sided 95% family
  coverage. Report paired differences, per-seed and per-array signs and
  individual condition scores. Require consistent benefit across seeds and
  arrays for the word "stable". The uncertainty interval conditions on the
  three fitted seeds. It does not establish generalization to new training
  runs, an arbitrary medium or a different physical system.
* Resample **objects**, reusing the same simulation index across arrays,
  perturbations and seeds. Use a deterministic paired cluster bootstrap
  with at least 20,000 draws. Image gradient, foreground, multiscale differences
  and selective error are secondary diagnostics. Compare predicted risk with
  energy, image detail and change on the same observation-defined support,
  including energy-stratified selection. Selective success alone cannot
  establish identifiability.
* **BP** translates a sparse backprojection to its dense target. Report
  RMSE, MAE, SSIM and PSNR with the public convention and fixed-range
  sensitivity where implemented. Compare global, stack, deep and U-Net
  separately by task and clock. For real SWFD report five held-out people
  with equal subject weights and paired differences by subject. Treat these
  as descriptive. Slices do not supply independent replicates. Retain the
  previously run native and adapted public controls with explicit budget,
  task and input labels. Do not rank BP against pressure or mix them into
  one score. A public benchmark record requires a like-for-like comparison.

## Accounting and release

The 192 new fits comprise 8 pressure methods × 2 arrays × 2 clocks × 3 seeds
and 4 BP methods × 4 tasks × 2 clocks × 3 seeds. The early 240-fit proposal
was reduced before launch. The omitted fits are not evidence. The earlier
development controls remain exploratory. See [assignment](schedule554.py),
[worker](confirm555.py) and [preflight](verify556.py).

Use batch size 16. Fixed updates are 11,000 for pressure and 21,000 for BP.
The time budgets cover measured setup and training, with 1,550 s for
pressure plus an amortized common geometry allowance and 1,590 s for BP.
The direct pressure network can spend the common allowance on training.
Charge each method for the full recorded worker time of its extra bank
divided across three seeds, rounded up, even when the bank includes other
controls. Charge linear BP preprocessing analogously. Report all seconds,
actual updates, and any overshoot. The timed comparison excludes common
dataset staging, historical search, evaluation, checkpoint export and
test-time transforms. It controls a defined training budget and does not
equalize total FLOPs, inference latency or prior research effort.

Commit the complete model inventory and hash the blind outputs before
authorizing access to references. A missing or invalid job blocks the full
release. Retry infrastructure failures with their original assignments and
record deviations. Do not replace weak models, change exclusions or select
a new endpoint on the held-out scores. An improvement on the simulated
channel problem does not demonstrate learned tissue physics or a universal
solution for sparse dynamical inversion.
