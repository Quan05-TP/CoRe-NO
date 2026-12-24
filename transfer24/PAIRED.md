# Fixed-update and timed propagation controls

Shared computation before linking to the [new measurements](COHORT.md).
No external scores are used. Train on the same simulation pages and
transforms as [the common thermal reader](LIBRARY.md), using its
profile and masking objective. Each replicate has the same start and
draw schedule for all seven procedures. The common 3-hidden-layer
width-176 network predicts 160 local source terms and 200 delay taps.
Its dimensions never change. The independent reader has unused taps.
The [implementation](characteristics.py) has explicit adjoint tests.

* The independent reader predicts the full profile directly.
* All others project the 4 receivers onto orthogonal cosine modes.
  In each mode the same linear transition advances the last hidden
  increment through three time steps and adds a source scaled by .38.
  The taps depend on the 75 inputs. No hidden value or velocity is
  an input, even for initialization. The first increment is learned.
* Symmetric allows a stay and signed transfers of one or two levels
  in both directions. Incoming retains only motion toward the center
  on each face. Outgoing reverses it. Standing reduces all transfers
  to motion at the same site. Scrambled changes the depth stencil and
  Backward reverses time. Incoming and Outgoing use the same prior
  tap magnitudes. For Standing the initial self amplitude is the sum
  of prior coefficients at the sites.
* Preferred thermal mechanism for the direct paired test is Symmetric.
  It uses the smaller forcing of Balanced from a separate
  [screen](CONTROLS.md). Neither the incoming orientation nor any
  direction selected after unblinding may replace it.
* [Paired fitting](paired.py) takes 96 draws per update, evaluating
  on the same 896 simulated development windows every 256 updates.
  Keep the best validation result up to 6144 updates and up to
  136 single-thread process seconds **separately**. Time includes
  the statistics, all validation passes and the snapshot copy.
  Finish the first step interval crossing both limits, charging and
  disclosing the overshoot but never using a late timed checkpoint.
  The 272-second ceiling over the entire run and 32768-update limit
  are safety bounds, failures must be reported. The data pages are
  prepared once and shared outside training time.
* Each of eight seeds supplies both outputs for both arrays. Report
  every control and measured costs. Further combinations can use all
  weights on equal terms only with their summed charges. Direct paired
  comparisons and broader common-library comparisons answer different
  questions. Do not charge one model for only its final short readout.

~~~sh
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.paired OUT "$mode" 0 1 2 3 4 5 6 7
done
~~~
