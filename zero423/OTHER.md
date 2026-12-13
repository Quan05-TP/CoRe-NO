# LK, AirfRANS and PDE-OBS data preparation

Run the commands from this directory with Python 3.11. The common requirements are NumPy and SciPy. Add requests for downloads, h5py for PDE-OBS and pandas, pyarrow and PyTorch for LK. A fresh output directory per version prevents accidental replacement. Only designated download commands access the network.

Each task produces train, val and test views with x [cases, tokens, features], q [cases, queries, 2] or [queries, 2], y [cases, queries, channels] and a Unicode group identifier. The first two columns of x and both columns of q are normalized coordinates. Padding must be excluded using the Boolean mask. Input metadata, IDs and alternate views are never additional model inputs. Provenance records contain SHA-256 hashes and dimensions. Use the normal training view to compute scales. Reserve test labels for the post-freeze evaluator.

## PDE-OBS V2

    python -u -B fetch_obs.py --root /data/zero423 --workers 3 --confirm

This sequentially acquires OP, OD and ON and builds the training views. Repeating the same command verifies already completed tasks and resumes missing shards. Omitting --confirm skips the separate confirmation set. To compile a single view or a small integration check use

    python -B other_data.py --raw /data/zero423/raw-obs --out /data/zero423 OP --download --workers 3
    python -B other_data.py --raw /data/zero423/raw-obs --out /data/zero423 OP --download --diagnostic

The explicit diagnostic option writes beneath diagnostic/ and uses three disjoint 25-record shards from the low-regime **training** split only. These numbers cannot be used as leaderboard scores. Omitting --download requires the local archive cache. Raw HDF5 shards are validated against the SHA-256 values in both pinned [release manifests](https://huggingface.co/datasets/ru1ch3n/PDE-OBS/tree/2f76db925083d1d9d17712dd8aa14b08b28406bd/october2026).

| Task | Corpus | Inputs | Labels |
|---|---|---|---|
| OP | Poisson rough ell0025 | U256 sparse solution values | Static scalar field |
| OD | Darcy medium ell009 | U256 sparse solution values | Static scalar field |
| ON | Navier–Stokes rough ell0025 compact t4 | U256 sparse initial vorticity | Next three stored vorticity frames as channels |

All three use 128 × 128. The compiler checks the original regime and split tags, parent IDs, view, ordinals, hash and complete shard counts. Each full slice has 9,000 training, 900 validation, 1,800 test and optionally 600 sealed confirmation examples. No coefficient fields or simulation parameters are exposed. The Dirichlet boundary ring is excluded from static sensors. Periodic inputs use the full grid. Alternate views C256, L256, G256 and U1024 are saved as x-only files with matching groups. Match by group before scoring. Confirmation variants have a confirm_ prefix. The numerical protocol follows the [October release](https://github.com/ru1ch3n/PDE-OBS/blob/main/docs/october_revision.md) and [parent-based mask design](https://github.com/ru1ch3n/PDE-OBS/blob/main/src/pdeobs/revision/v2masks.py), replicate 0. Report comparable metrics only after replaying the official scorer.

## AirfRANS

    python -u -B fetch_air.py --root /data/air-source --archive-only
    python -u -B fetch_air.py --root /data/air-source
    python -B other_data.py --raw /data/air-source/Dataset --out /data/zero423 AR

Repeat the last command with AR0, AA, AG and AF. The archive-only command is optional. It keeps the resumable 10,029,067,577-byte ZIP and verifies it without retaining decompressed members. The second command reuses that ZIP. Download plus extraction requires about 26 GB of free space, in addition to the compiled outputs. The downloader checks the official archive's expected central directory SHA-256, declared sizes, names, traversal, type and CRC of every file plus the SHA-256 of the split manifest. It prints the complete archive SHA-256. Use --sha256 for an independently known whole-file digest. The two embedded digests are derived from observed official server bytes, not publisher signatures. A server must support HTTP ranges. A failed partial download can be resumed. The program refuses to overwrite a completed Dataset directory.

The parser handles the original [preprocessed binary VTK files](https://airfrans.readthedocs.io/en/latest/_modules/airfrans/dataset.html) with inline zlib arrays. The [case naming convention](https://airfrans.readthedocs.io/en/latest/notes/simulation.html) determines inlet and geometry family. The 4-digit/5-digit family split is a new experiment.

| Task | Train / validation / test cases | Inputs |
|---|---|---|
| AR | 454 / 50 / 496 | Official Reynolds split, 16 pressure taps |
| AR0 | 454 / 50 / 496 | Reynolds without pressure taps, separate fit |
| AA | 724 / 80 / 196 | Official angle-of-attack split, 16 pressure taps |
| AG | 441 / 48 / 511 | Train on 4-digit, test 5-digit NACA profiles, 16 pressure taps |
| AF | 720 / 80 / 200 | Official full split and all-node supervision, no pressure input |

Validation is a deterministic shape-grouped subset of the original training set. The official Reynolds, angle and full splits retain their original test cases. They need not guarantee unseen geometry. All views use 240 wall tokens encoding geometry, inlet velocity, normal, pressure availability and pressure. Tap locations use eight arclength midpoints per side. Wall membership comes from matching geometric coordinates, without inspecting internal velocity. The same source template selects 256 distinct physical nodes outside the permanent core [-0.5, 1.5] × [-0.3, 0.3] m in AR, AR0, AA and AG. Test labels cover all interior points. Score core and full interior separately. The core and wall flags, lumped area weights, validity mask, case and geometry are retained in the memory-mapped split folders. AF retains all mesh labels but compresses input geometry into wall tokens, so it is an adaptation. Do not claim an exact reproduction of the original full signed-distance point-cloud encoder. The four labels are velocity components, pressure divided by density and turbulent kinematic viscosity.

## LK

    python -B other_data.py --raw /data/lakes/v2_01 --out /data/zero423 LK --met /data/lakes/meteorology_full10_13k.npz --exclusions /data/lakes/field-lake-dev.json

The private input folder contains all13k_profiles_packed.pt, profiles.parquet, lakes.parquet and splits.parquet. Supply the project pilot exclusion file privately. It must contain input_hashes for these files plus weather, and 150 distinct exclude_entity_ids. No raw data are distributed with these utilities.

The retrospective discovery cohort excludes prior holdouts and those pilot entities. Cross-entity HydroLAKES ID and rounded-coordinate collisions are excluded conservatively. The split hashes whole entity IDs. A deterministic position library rotates three source depths among geometry-feasible layouts, with a 0.5 m tolerance. No water temperature is used to select locations. The model input consists of 90 days ending on the day before sampling, each day's previous complete month's shortwave flux, annual cycle, coordinates and external elevation. The normalized depth is z/(10+z) for z in metres. No target internal reading or profile maximum depth enters x. Evaluate at native positive depths only. Use the supplied weather-cell and station IDs for clustered sensitivity. This is retrospective validation, not a guarantee of new prospective blind observations.

## Smoke checks

    python -B test_other.py -v

Set ZERO423_DIAGNOSTIC to the diagnostic directory containing OP, OD and ON to also check the partial-input alignment against the compiled real training-only examples. Offline unit tests use no cluster resources.
