# Atlas public data and retrospective Lake cohort

Run from the repository root, Python 3.10+ with NumPy, scipy, h5py and requests. Use a new destination outside the checkout. These protocols adapt public datasets to external-only inference and sparse-source supervision. They are **not** native leaderboard evaluations. No upstream data or credentials are included.

```sh
# $OLD is the previous zero423/data root (LDC, HX, LK subfolders).
python -m atlas.public --root "$DATA" --legacy "$OLD" --tasks LDC HX Lake

# Fresh upstream acquisition; AR is unnecessary here if using the cache route below.
python -m atlas.public_fetch --raw "$RAW" --tasks EL PO CY AR --workers 2
python -m atlas.public --root "$DATA" --raw "$RAW" --tasks AR CY EL PO
python -m atlas.public --root "$DATA" --verify-only
python -m unittest atlas.public_test
```

The last verification command requires all seven compiled tasks. Add `--tasks` for a subset. Compile also accepts `--download` to fetch missing originals. See [MIMONet](../zero423/PUBLIC.md) and [Lake source/AR documentation](../zero423/OTHER.md) to rebuild source views. Lake requires the private observation and weather files with pilot exclusions. The optional `--air` argument points to the extracted AirfRANS Dataset folder. The conventional raw layout is:

```
RAW/
  Dataset/manifest.json
  Dataset/<case>/<case>_{internal.vtu,aerofoil.vtp}
  cylinder_flow/{meta.json,train.tfrecord,valid.tfrecord,test.tfrecord}
  elasticity-circlehollow-m1/{train.nc,test.nc}
  poisson-square-bc4/{train.nc,test.nc}
```

The OLBC and CylinderFlow originals alone require about 55 GB. AirfRANS full acquisition additionally needs ~25 GB including extraction. Allow space for the views and journals. Repeating a partial transfer resumes at the byte offset with a validated Content-Range; a server refusing ranges stops that download. Do not mix transfer modes. Non-streaming OLBC/CY MD5s are checked before conversion, SHA-256 recorded. Compiled directories are published by a same-filesystem rename. An existing output is verified, not replaced. Keep data, raw credentials, tap bundles, logs and test labels out of Git. Mount only train and val for a trainer, leave test to a post-freeze evaluator.

An alternative low-disk CY compiler needs `google-crc32c`. Re-run its identical command after interruption. It checks every TFRecord's length and content CRC32C, keeps a rolling window of byte ranges and atomic per-trajectory receipts, and validates each complete split against the GCS object CRC32C. A non-resumed split additionally checks its publisher's MD5. No complete TFRecord is kept. Only the fully verified publication in DATA/CY may be consumed, never DATA/.CY-staging. Do not run two workers against the same temporary directories.

```sh
python -u -m atlas.public_cache.cylinder --root "$DATA" --raw "$RAW" --workers 6
```

## AirfRANS volume reuse

A previous zero423 materialization contains only sixteen pressure values. The original ZIP directory, manifest and five-case transport batch manifest must match the pinned previously compiled archive. The optional helper uses the original ZIP's byte ranges for all 1,000 pressure surfaces (about 43 MB compressed). It does not re-fetch 3-D VTK volume data. The approved cache is the directory containing `complete.json`, `manifest.json`, `source-tail.dat`, and optionally `cases-*.zip`.

```sh
python -m atlas.public_cache.air --cache "$CACHE" --surfaces "$SURF" --download --fetch-only --pack-taps "$TAPS"
python -m atlas.public_cache.air --cache "$CACHE" --root "$DATA" --taps "$TAPS"
# If the five-case batches are unavailable, use the legacy AR materialization instead:
python -m atlas.public_cache.air --cache "$CACHE" --root "$DATA" --taps "$TAPS" --legacy "$OLD"
```

Validate the SHA-256 of the tap bundle before transfer and after receipt. The compiler cross-checks original surface hashes and the old sixteen physical pressure and coordinate values. For each half-airfoil, even indices are the original eight midpoint sensors and odd indices add eight unused native positions. Wall tokens carry no pressure or fixed tap flags. The primary score uses the same sixteen even indices as the historical study. [AirfRANS dataset](https://airfrans.readthedocs.io/en/latest/notes/dataset.html).

## Splits and units of independence

| Task | Rows train / val / test | Source labels, validation, test |
| --- | --- | --- |
| AR | 454 / 50 / 496 | 256 labels exterior to the central box, closest 64 eligible labels during validation, all non-wall points in the box for testing weighted by lumped cell area. One row per operating point. |
| CY | 16000 / 1600 / 1600 | Sixteen windows per official trajectory. Train 64 area-sampled interior positions, validation 64 in the wake, test whole wake. Compare by trajectory, not frame. |
| LDC | 3159 / 790 / 988 | Fixed 42 peripheral labels. Validation rotates contiguous quarter sectors by object. Test 841 central nodes, node mean only. |
| HX | 1082 / 154 / 310 | Fixed 40 peripheral labels. Same validation policy. Test 627 central nodes, node mean. |
| EL / PO, each | 7604 / 844 / 256 | Hold out 844 objects by train-only SHA order. 64 area-sampled interior positions, validation in deepest quartile, test all interior points with approximate lumped Delaunay area. |
| Lake | 491 / 361 / 748 on the historical export | Three sparse depths in train/val. Preserve the 67 test entities and 58 weather groups; drop complete earlier entities with any later weather-cell collision before train. Remaining train 100 entities, val 33. Retrospective only. No independent new external cohort is bundled or scored. |

- [Google DeepMind MeshGraphNets](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets). File MD5s from the publisher's [GCS object index](https://storage.googleapis.com/storage/v1/b/dm-meshgraphnets/o?prefix=cylinder_flow). Raw schema [meta.json](https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow/meta.json). CY uses only the inlet velocity at t, geometry, time and 32 trailing pressure frames through t. The first official training mesh has 24 distinct cylinder nodes, so the candidate panel is **16** actual taps, not 32 interpolated values. Sensor-budget curves through 16 remain possible. Wake mask is the fluid part of [1,6] diameters downstream and ±1.5 laterally. The optional y8 field is a lead-8 target, not an input or proof of a separate forecast evaluation.
- [OLBC collection](https://zenodo.org/records/18377370), [EL files](https://zenodo.org/records/18377539), [PO files](https://zenodo.org/records/18377501). Use measured boundary indices, not a nominal token count. EL and PO first official records expose 1308 and 1116 boundary positions respectively. Exclude geometric boundary nodes even when a junction has no explicit BC. Poisson body source is withheld, as are pre-computed harmonic extensions and solution-derived tensors. Different unseen sources may make a single answer unidentifiable. Fixed-domain Delaunay quadrature discards triangles with only boundary vertices; it is not the solver mass matrix.
- [MIMONet release](https://zenodo.org/records/21986357). These are the original sparse zero423 views, not LDN or HXN dense-source data. Lake is a retrospective nonpublic cohort, not a public benchmark.

## Sample schema

Each DATA/task/{train,val,test}/id.npz has float32 arrays x [N,8], q [Q,2], y [Q,C], w [Q], sx [K,2], sy [K,T]. x columns 0 and 1 are unit-box positions or normalized time and a placeholder. sx are candidate positions, sy the protected readings (AR 32×1, CY 16×32; others 0×1). Only revealed values may enter the model. Metadata group is the independence key, not a feature. Train batches must not include y, y8, identities or unseen candidate values in model inputs. Test views include full answers, and must be isolated from training.

| Task | x columns 2–7 | y |
| --- | --- | --- |
| AR | wall=1, inflow u/v, normal x/y, 0 | u,v,p/rho,nu_t |
| CY | inlet flag, cylinder flag, inflow u/v (inlet only), radius, t/599 | u,v |
| LDC | lid speed, remaining zero | three native output channels |
| HX | heat flux, two inlet scalars, remaining zero | channels 1,3,4,5 |
| PO/EL | Dirichlet/Robin coefficient, N-or-Robin flag, g for each component | scalar solution / displacement vector |
| Lake | daily air Celsius, wind u/v, prior complete month shortwave, annual cos/sin. Final separate token holds latitude, longitude, elevation in columns 2–4 | native water temperature Celsius at q_y=z/(10+z) |

Hashes verify integrity of a specific export. Nominal schema tests do not substitute for verifying every real file, split, group and channel before scheduling GPUs.
