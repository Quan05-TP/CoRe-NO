# Conditional propagation of differences

[Secant](secant.py) asks a stronger question than a squared contrast
loss. Can the locally inferred propagation map send the three
**observed** difference directions to their measured internal
responses, and can its input be estimated without observing the
other states of the system?

For training, let X and Y contain four aligned exterior histories
and strips. Call their averages x0 and y0. Denote the three non-DC
rows of the order-four Hadamard matrix divided by four by H. The
whitening W uses training exterior differences only.

For each input x, compute a predicted baseline b, a predicted
displacement d (in whitened coordinates), and a conditional linear
operator A = B diag(w(x)) R with a shared pair of rectangular
matrices. The output in the main variant is

    b(x) + A(x) d(x).

Only in training, penalize errors in d relative to (x − x0) W, in b
relative to y0, and in the three transported directions
A(x) [(H X) W] relative to H Y. Also supervise the total response,
its contrasts and the response to the estimated displacement.
The main operator has neither a hidden velocity input nor an oracle
reference solution. For a fixed x this is a linear approximation to
three finite differences. It need not be the Fréchet derivative of
the full prediction, and when H X loses rank even a perfect fit only
identifies the action of A on a subspace. Unit scaling variants also
multiply b and A by an observed positive amplitude.

The ablations test changes in scaling, availability of the operator
supervision, use of the correction and relative weight of the
differences. Direct removes the physical correction and its separate
supervision. Its trunk and extra latent coordinates remain available.
NoMap removes auxiliary supervision of the split and the transport,
not its parameterization. NoTeacher removes just the observed secant
constraint. Probability outputs are detached probes of the training
events. Their calibration has not yet been assessed.

This is development on two layouts, two seeds and 24 settings with
32,768 steps per fit. Each update contains 128 quartets from each of
three banks. No time matching and no evaluation on the reserve in
this stage. The loss and scaling are hypotheses, not conclusions.
