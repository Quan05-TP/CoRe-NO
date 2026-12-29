# Prospective companion test of conditional propagation

This is an independent companion to the predeclared [H60 study](SCORE.md). No H60 test score or purchase has been read in designing this split. Keep the two decisions separate. A companion result cannot rescue a failed main test. The original runs on earlier data exposed excessive rejection of correct, small responses and an inability to decode waves with more than one spatial frequency.

## Holdout

Reserve four additional simulation panels from the [pinned APE2D archive](https://huggingface.co/datasets/thuerey-group/pde-transformer-ape2d-full/tree/fa711d56a1a58705c3d8e889830b459fd92733f0). The HDF5 metadata determine the offsets. For each file use its last 96 simulations. Read the first component only. Keep both blocks, all pitches and centers, the signed increment and the 27+48 protocol of [the primary archive](RESERVE.md). Use gap 14 only. This is a new split for this group, drawn from the full files, not the upstream leaderboard split. Earlier research has studied related problems including diffusion, Burgers dynamics, reactions and fluids. Do not call these four physical phenomena unseen in the literature or disjoint mathematical classes from all source priors. No fitting on any of these records or use of their identities, coefficients, spatial pitch or other components at inference.

| File stem | Zero-based simulation indices | Output |
|---|---|---|
| diff | 504–599 | scalar |
| burgers | 504–599 | first velocity |
| gs_alpha | 4–99 | first concentration |
| decay_turb | 504–599 | scalar |

The four panels carry equal weight. Use 96 common trajectory counts across equations and eight paired seed weights for 10,000 cluster draws using seed 619173. Audit duplicate blocks against H60 and within these files. Do not replace any record. Shared or unaligned repetitions must be disclosed and invalidate an independence claim. No alias of a previous target may serve as a new test.

## Target questions

1. Does transporting spatial covariance through competing evolution laws recover signed responses at a distance more reliably than a differential fit at a single instant? Study this using the frozen H53 source checkpoints from H60. No additional pretraining, no postprocessing with hidden responses. Report H60, strong analytic, learned and compute-matched ablations using exactly the same paid observations. Decisions must be computed before optional blocks and forecasts committed before the answers.
2. Can a conditional uncertainty estimate distinguish when measurements leave genuinely different hidden evolutions unresolved, including an exact observational collision? Test the theory independently of the public data on coherent and incoherent dynamics, with no performance claims drawn from mere membership in our own prior.
3. Do the chosen extra measurements improve reconstruction over the best fixed choice, matched independent draws, and other pilot-driven policies? A difference between two fixed layouts cannot establish an adaptive advantage. Include the same centered and uncentered criteria as H60.

Commit the algorithms, evaluations, precise controls, inference budgets and falsification rules in advance of any pilot access. The reserve step alone only permits retrieval, extraction, separation and integrity checks. This test does not alter H60 selection, code or ranking.
