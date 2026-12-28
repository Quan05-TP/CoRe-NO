# Additional controls separate from the reservation

Planned after the source tuning and archival identity check and before
scoring any reserved labels. Preserve the original [reservation](RESERVE.md).
This supplement cannot replace RelayPlain, add to the predeclared 47-way
envelope, or change the statistical decision. Evaluate the expanded envelope
as a sensitivity analysis. Do not select favorable auxiliary seeds or
modules after unsealing.

## Auxiliary learning with the original labels

[PatchTeacher and PatchDirect](auxiliary.py) have identical inference
graphs. Each of the eight exterior views encodes the ordered measurements,
local differences, positions and timing. A learned vote combines predictions
in the original orientation. The only complete training target available
consists of 48 signed changes, at 16 sites and three leads. An auxiliary
encoder embeds these in the local coordinates of each view, feeding the
same odd decoder used for the predicted latent. The teacher branch uses
a reconstruction loss, a batch variance floor, and a detached target for
regression from the exterior branch. PatchDirect weights the three
auxiliary losses by zero but executes the same graph.

The tension between predicting an internal representation and achieving
low physical error is also addressed by [SCOPE](https://arxiv.org/html/2609.36527v1).
This test is a smaller analogue under label parity. It lacks complete
coefficient and state fields, an EMA target encoder, separate initialization
and decoder refitting, and gradient-norm caps. The whole inference model
uses the common evaluation EMA, just like every other H53 reader.
Both arms reuse the frozen three learning rates, paired tuning seeds,
eight final seeds and both clocks. The question is whether latent training
helps this matched architecture under the available supervision.

## Direct optimization of acquisition reward

With 45 unordered actions the finite expectation under a softmax policy
is cheap. Use the same synthetic records, all 45 counterfactual losses and
the same frozen RelayPlain per seed and clock as in the primary policy
study. Require a byte-identical reconstruction of the source bank. Reuse
the 8,192 updates and 35 seconds settings, batch size, learning rate and
minibatch draws of the original six policies. The exterior features and
architecture for scoring are shared with Paired. All four new methods
deploy by deterministic maximization.

* Expected maximizes the exact average of the centered normalized reward
  under its predicted categorical probabilities with entropy weight 0.1.
  Center and scale on a common source trajectory. No future readings
  enter the decision.
* Endpoint does the same but restricts the pair logit to a sum of
  endpoint scores.
* Ranked minimizes cross-entropy to a soft distribution computed
  directly from the realized action values.
* Regret puts extra weight 0.5 on worsening the original layout within
  a realization, then regresses differences with the same robust loss
  as Paired.

The payoff construction is related to the reconstruction feedback in
[LASER](https://arxiv.org/html/2604.19355v1) and [constrained placement
policy learning](https://arxiv.org/html/2605.14137v1). Here the action
space is a one-step archive query. There is no mobile sensing, full mesh
information, learned transition model or multistep PPO. Direct expected
reward uses the analytical gradient over the available finite choices.
These comparisons do not establish superiority over the original papers
on their tasks.

Report all six panels and both budgets with the original cluster draws.
The acquisition supplement uses the original readout cache for evaluation
only. Record order hashes before unsealing. Compare with the baseline
set and the augmented set and show the identity of each winning method.
All auxiliary results are descriptive.
