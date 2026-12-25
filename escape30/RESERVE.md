# H30 independent extensions of the propagation experiment

Freeze the selection rule before inspecting any performance on these data. Header,
time, axis and source index checks are allowed. Record the source bytes and the
observation and hidden-target hashes separately. All examples have seven ordered
states. Only 75 exterior values up through state 4 are passed to a predictor.
The score is the error in the signed 5-to-6 increment in the central 4 by 4
of a 20 by 20 field. The entire middle 10 by 10 is absent. See inverse29
for measurement indices. No fitting or transductive adaptation across test cases.

* [AFiD](https://github.com/xinzhiqian/PINN-for-2D-Rayleigh-Benard-convection/tree/acee4f2874d60de2e83e9f5f966fdaa66bde26fe)
  temperature K_star, all consecutive non-overlapping groups of seven after
  subsampling at each stride 1, 2 and 3 starting at 0. The file contains
  97 by 97 points and 100 stored time stamps. The intervals have no implied
  unit here. Follow the plotting reader's horizontal second coordinate.
* [RBC-PINN](https://github.com/DLR-AS-BOA/RBC-PINN/tree/315ed6643ee97d3717dd4ad4a273e118d943e310)
  1E6_07 frames 0 through 10. Use temperature column 7 in [x,z] at fixed y
  and [x,y] at fixed z for indices 2,6,...,62, starts 0 and 4. Average nodes
  by bins as in H29. Both this and AFiD each supply **one** realization.
  Sections, overlapping times and sampling strides are descriptive contrasts.
* PDEGym Wave-Layer and Wave-Gauss global ids 7572 through 7955 per family.
  Verify hashes against every earlier start and across both families. Same
  elapsed time and observation geometry as H29. FM4PDE periodic chunks 144
  through 191 inclusive (1584 through 2111), same frames as H29. These are
  fresh trajectories in the previously tested families.
* [SubsurfaceGen](https://huggingface.co/datasets/subsurfacegen/field-scale-dataset/tree/c612dc2255f6dc4a139bb667f12eaaedf61a8d3d)
  unused files in the provider train partition, never used for fitting.
  For each of 41 shared geological models, traverse train slice ids in ascending
  order and take the first two at least 60 indices away from H29 test-in and
  each other when orientation agrees. Cross orientations can intersect. Use
  both 3–8.5 and 3–17.5 Hz, frames 48 through 66 at step 3, and the same two
  views as H29. 41 clusters, 328 examples. A joint band, time and slice
  shift on shared models, **not** held-out geology.

A separate protocol must lock any additional solver, test synthesis, candidate,
comparator, resource controls and success criteria before opening the targets.
Keep previously exposed results distinct from this challenge. A new external
source is not a new physical law and one run cannot establish repeatability.
