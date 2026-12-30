# H66 evaluation contract

[Input custody](FIELD66.md) · [paired fits](PAIRED66.md) · [mathematics](ORDER66.md) · [commitments](COMMITMENTS.md)

H65 has now been seen. The archives, observations, input digests, and nominated reader were fixed before H65 scoring. The decision learning and the following analysis are frozen before evaluating any H66 pilot. No H66 outcome will change this nomination.

## Primary method

Interleave, with Intercept. Same algorithm and weights for all targets for a given seed and budget. The reader receives one paid observation packet. The selector receives the 27 pilot numbers, nominal unit step, and gap. It knows the alternative addresses but never their values. The six actions purchase 48 measurements apiece. The test does not cover choosing a new physical variable, arbitrary layouts, future observations or access to other examples in the target system.

Intercept uses the apparent direction, sign, profile error and sizes of ordered jumps on the pilot. For each layout it computes features from conditional variance reduction under the uniform single-jump model. It learns the utility of purchasing one layout from all source counterfactuals, keeping the seventh reference of zero spatial change. NoAddress withholds the explicit layout moments. NoInterleave removes directional and increment-specific weighting and the associated mode features. NoDispersionCost removes the resolved and residual second moments. CoverageOnly removes the final direct pilot feature path but still uses it to adjust weights on directions. None of these deterministic control changes relaxes the input restriction.

For each of eight paired slots reuse 30 paired H65 reader weights, train eight new readers, and retain all 14 analytical and 25 H53-derived corrections. The original 11 learned policies, the proposed policy, and its four ablations each get new weights on each of the two Interleave endpoints. The 16 policies share exactly the same source counterfactuals, seed, minibatch order and time/step opportunities. Six fixed plans, the best constant plan on the synthetic source, and 22 analytic controls complete the 45 deployable policies. Reports include 560 receipts, of which 240 are shared with H65. The reader clock is 165 seconds or 32,768 updates. The policy clock is 60 seconds or 16,384 updates. Calibration and selection do not use target cases. No separate search budget is spent.

## Blind scoring

1. Require the fixed input hash, distinct pilot, purchase and label files, all training and timing checks, and all 96 policy outputs. Publish the decision hash before releasing optional values to any method. Compute every possible response using only its own packet and scalings at the corresponding measurement stage. Publish a second digest binding 3,684 prediction files and a latency ledger before joining answers. Each model is evaluated on its own sealed choice or under a named fixed common policy. No model can compare alternate outputs to infer its own answer.
2. Repeat the [H65 mechanical scoring](CONTRACT65.md) on the **three equally weighted panels**, with a paired Earth-product mean also reported. Retain the ratio of summed RMS losses to summed truth magnitudes using all registered windows. Report the centered signed last increment as primary, with the full increment as a guard. Distance 14 is primary and 4 is secondary. Each resampling draw uses one common vector of 8 seed multiplicities, one draw of 32 Drop trajectories, and a common draw of 24 calendar quarters across both Air and Ocean. Use the same 10,000 draws for all comparisons with seed 6639051. Quarters approximate dependence within time blocks. There is no test of independence across long climatological regimes.
3. Compare 77 readers at the identical Intercept observations, purchases with Interleave fixed, and all 3,465 feasible pairs. Include the uniform and matched-frequency controls in the purchase view, and exclude hindsight from contenders. Measure each common competitor and the separate best rival per system, reselecting within every draw and separately for the full guard. Report per-system simultaneous intervals at 98.3333% and macro intervals at 95%. Require the same two or more panels with positive lower simultaneous limits against the whole envelope at **both** budgets in each view. For that view also require a positive macro lower limit against the single and systemwise rival and a full error ratio upper bound at most 1.01 for each budget. For decision additionally require the macro criteria for matched random, fixed and learned competitors. All three views must pass for joint success. For a separate attribution to explicit order geometry require improvement over NoFront and NoAddress respectively using positive 95% lower bounds at both budgets. Direction, timing, inferred confidence, sensor frequencies, time strata and support at gap 4 are descriptive.
4. Independently recompute all 337,248 point-score comparisons on CPU, including fields, random controls and all acquisition combinations. Require agreement within 2e-9. Keep the original dates and selected windows together. A synthetic-only validation with 17 draws and a separate finite example exercises the inference code. Neither is test evidence. Inference throughput is extra cost analysis, with the full bank cost charged to each shared analytic correction. Training opportunity, achieved updates, overhead, inference latency and FLOPs are different quantities. No assertion of equal inference FLOPs follows from the protocol.

## Reproduction on the cluster

Use the paired source caches and the original H65 training outputs described in [RUN65](RUN65.md). The staged driver is [run66.sh](run66.sh). Each rank has four A800s and a single shared working directory. The field decoder uses numcodecs 0.11.0, in this run installed without dependencies inside the cluster experiment directory and added to PYTHONPATH only for input handling. Run commands labelled RANK on both hosts. Wait for both when crossing a stage boundary. The input and train stages may overlap when all input custody rules hold.

~~~bash
bash "$SRC/infer60/run66.sh" "$RUN" 0 checks
bash "$SRC/infer60/run66.sh" "$RUN" "$RANK" input
bash "$SRC/infer60/run66.sh" "$RUN" 0 inputs
bash "$SRC/infer60/run66.sh" "$RUN" "$RANK" train
bash "$SRC/infer60/run66.sh" "$RUN" 0 lock
# Publish LOCK66 before prediction.
bash "$SRC/infer60/run66.sh" "$RUN" "$RANK" predict "$LOCK66"
bash "$SRC/infer60/run66.sh" "$RUN" 0 seal "$LOCK66"
# Publish SEAL66 before response joins.
bash "$SRC/infer60/run66.sh" "$RUN" "$RANK" score "$SEAL66"
bash "$SRC/infer60/run66.sh" "$RUN" 0 report "$SEAL66"
~~~

The source validator checks each timed checkpoint's draw and clock against H53. It does not assert bitwise equality across reruns under a wall-time budget. Do not substitute any earlier study's archive hash or a digest from another run.
