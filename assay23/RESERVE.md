# Independent check of packet transfer

The [ongoing tournaments](../observatory/h22/PROTOCOL.md) are unchanged.
This extension uses fresh trajectories. It will have its own nomination
and scoring gates. The analytical transfer experiment and its scalar
diagnostics use a 75-reading layout at a time. No ground truth, file
names, runs, neighboring views, initial conditions, system labels or
physical sample rates enter a model. The signed center increment,
permanently hidden square and two time grids are unchanged. In particular
all observations stop at zero and the forecast is +2 minus +1.

### Populations declared before data collection

1. [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
   and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss),
   global trajectory IDs 9732–9971 inclusive in each. Use the identity,
   geometry and timing checks of [the prior readout](../observatory/h19/DATA.md).
   These are new starts of familiar wave generators.
2. [Dedalus convection](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus),
   archived buoyancy. Use train files 8–43 and 116–119 inclusive, 40
   clusters with five trajectories each. All other train files and the
   official test files were used previously. Parameter coverage of the
   full archive was inspected in the H16 metadata survey. The cut,
   quadrature, target and 75 readings match [H19](../observatory/h19/DATA.md).
   The forcing tuples and wave starts must be disjoint from those
   in H16 to H22. Never choose alternatives based on model outputs.
3. [Boussinesq Rayleigh–Taylor mixing](https://huggingface.co/datasets/pmukhop/rti-dataset-boussinesq)
   at revision 076f4327d853be604c83b17132e185aaf971ecbe
   by [Mukhopadhyay et al.](https://arxiv.org/abs/2606.01470).
   A separate transfer **stress** test. Use the normalized concentration
   stored in t0_fields/density. Never supply velocity. The public archive
   has five independent DNS runs, three train, one valid and one test.
   Use **all five** as held cases for this study. Keep 128 by 128
   vertical y,z slices at x-index 64. For each run from 101 saved frames
   take cutoffs 23, 38, 53, 68, 83 and 98. These span frames 11 through
   100 inclusive in disjoint windows. No skipping small or difficult
   changes. Apply the same [disjoint area projection](../ident/panels.py)
   as for the waves. Report 30 windows but just five clusters and no
   stable-win claim. Measurements of a different scalar in a different
   flow cannot count as another temperature or acoustic success.
   Confirm that the periodic dimensions are x and y. If data are
   unavailable or checks fail, report the failure separately.

The first two items give three panels and 680 queries of previously
studied archive types. They are custom holdouts. Item 3 gives a new
archive and different application. A method can fail independently on
each panel. Report all of them. No test case becomes an extra training
or validation record. This declaration fixes the data before ingest.
The model roster, contrasts, budget and statistical rule must be fixed
before a first blind prediction. Only the curator can join the reference
arrays with the sealed forecasts.
