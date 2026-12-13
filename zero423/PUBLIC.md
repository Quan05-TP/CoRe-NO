# External data for the zero-interior experiments

Run the commands from the repository root. The compiler uses Python 3.11, NumPy, h5py and requests. Keep all outputs outside the checkout. Allow at least 12 GB for the selected ranges, decompressed members and converted arrays, more if you keep both original archives or repeat conversions. The public files are third-party data and are not bundled in this repository.

## Data sources

* [MIMONet Zenodo release](https://zenodo.org/records/21986357) and the [virtual sensing paper](https://www.nature.com/articles/s41467-026-77463-7). The deposit specifies CC BY-NC 4.0 for data. Verify license terms for your use. MIMONet.zip is 3,742,184,910 bytes, MD5 8431dd237ee0214cca06f0a96758d150.
* [CNO Representative PDE Benchmarks](https://zenodo.org/records/10406879) and the [reference loaders](https://github.com/camlab-ethz/ConvolutionalNeuralOperator/blob/6e765198aa02b56352e0a3437104b9d9e337176e/CNO2d_classic/Problems/CNOBenchmarks.py). data.zip is 2,379,635,051 bytes, MD5 268a51a9c90f4ee01cd0c1495664ec25.

## Preparation

The compiler accepts a subset of the task codes. These examples use shell variables in bash.

    export RAW=/path/to/cache
    export DATA=/path/to/converted
    python -B zero423/public_data.py LDC HX LDN HXN LR LC --raw "$RAW" --out "$DATA" --workers 2
    python -B zero423/public_data.py RP RW RN RD --raw "$RAW" --out "$DATA" --workers 2 --ood

If you already have the unmodified Zenodo archives, avoid the network by adding the corresponding local paths.

    python -B zero423/public_data.py LDC HX RP RW RN RD --raw "$RAW" --out "$DATA" --mimo-zip /data/MIMONet.zip --rpb-zip /data/data.zip --ood

* Remote mode requests byte ranges for an allowlist of data files only. It checks each response range and length, pins the central directory by SHA-256 and validates each extracted file against its uncompressed size and ZIP CRC. This does not check the MD5 of the complete remote archive. Local ZIP mode checks the complete MD5. Both modes record per-member and per-split SHA-256 hashes. Neither runs archived code nor deserializes checkpoints.
* On transfer failures, rerun the same command to reuse completed ranges. A damaged cached member or range fails validation. Quarantine that file before retrying. Do not use two downloaders for the same missing ranges. The optional flag --wait-cache-minutes N waits up to N minutes for an external downloader, compiling ready tasks before resuming any missing ranges. --download-only validates and extracts requested members without constructing the training views.
* A task directory appears only after all requested splits have been written and validated. The compiler refuses to replace existing outputs. Use a new output root when adding --ood to a completed ID-only collection or changing the protocol. Existing views with matching task and file hashes are reused, so choose distinct roots for revisions.
* Keep the acquisition cache and the full-field native tracks away from a sparse trainer. A model should see only its own train and validation files. Keep test and optional ood files in an isolated evaluator. Hashes establish integrity, not access control. The compiler never fits normalizers to test labels.

## Interface and protocols

Each task has train.npz, val.npz, test.npz and provenance.json, plus optional ood.npz for RPB. The arrays are x[N,M,d] for external tokens, q[Q,2] or q[N,Q,2] for query coordinates, y[N,Q,C] for the original values, and group[N] for case identifiers. Only the first two coordinates of x and the query locations are mapped into the unit square. Train-split standardization belongs in the learner. Converted data use float32. Report errors in original physical units and declare any differences from each upstream model's preprocessing.

| Task | Input and output | Development/test policy |
|---|---|---|
| LDC | 90 samples of lid speed, with normalized time in column 0. All three target channels in the published order. | 3,159 train and 790 validation examples from the first KFold split of 3,949 examples, five shuffled folds, seed 12345. Separate official test set of 988. Fixed 42 training nodes. |
| LR, LC | Same trajectories and test region as LDC. | LR uses 42 deterministic, case-dependent locations. LC uses 168 fixed locations including the LDC set. |
| HX | 100 heat-flux profile samples with normalized index in column 0. Two inlet scalars repeat in columns 3 and 4. The outputs are channels [1,3,4,5] of target.npy. | Use release order, first 1,082 for training, next 154 for validation, last 310 for testing. Fixed 40 training nodes. |
| LDN, HXN | Same inputs, complete target fields for supervised training. | Full-node reference comparisons with the above splits. LDN uses one fold only. This does not reproduce the original five-fold model selection or published checkpoint scores. |
| RP | 64 by 64 Poisson input to solution. | First 1,024 train, 128 validation from offset 1,024 and 256 test from 1,152. |
| RW | 64 by 64 wave input to solution, t=5. | Same offsets as RP. |
| RN | 64 by 64 shear layer. | 750 train, 128 validation from offset 768, 128 test from 896. Separate OOD data at 128 by 128 are spectrally restricted to 64 by 64. |
| RD | 64 by 64 Darcy. | The XC view has 247 train, 126 validation and 128 test cases after input-only deduplication. RD training cases may supply explicit context only after the source model is frozen. |

The original RD partitions have 256/128/128 rows. Three training fields equal held-out test inputs, six training fields equal validation inputs, and two validation rows repeat earlier validation fields. The compiler preserves **all** official test cases. It uses input-field hashes only, retaining the first occurrence in test, validation and training priority order. The discarded indices and their retained matches are recorded in provenance.json. No test outputs are used in this decision. Separate OOD views are optional and should be checked against the context bank before any OOD claim.

For LDC, LR, LC and HX the permanently unmeasured region is the centered square covering 20% of the normalized bounding-box area. Farthest-point selection or rotating layouts use only coordinates outside this square and omit a one-percent strip near the outer box. The boundary strip does not guarantee separation from complex internal fins. Each trajectory exposes all designated output variables at its sampled locations only. Validation has the same sparse-label budget. Test scores cover the central region only, with 841 LDC and 627 HX evaluation nodes. The current exports carry no finite-volume cell areas. A node-average score must be named accordingly. An area-weighted claim requires additional geometry-aware quadrature verification.

The RPB compiler follows the task-specific index ranges above, retaining original unscaled field values. Its 64 by 64 coordinates use ij array order. Report ID and OOD separately. RP, RW and RN require the input function across the domain, making them forward-operator tests. RD uses coefficient fields paired with pressure fields. These tasks do not establish the strict zero-interior claim by themselves.

Run the offline smoke checks with:

    python -B zero423/test_public.py

These checks test synthetic fixtures, the central-region exclusion, independent case views, channel selection, Fourier restriction of a constant field and a deliberately corrupted ZIP fragment. They cannot prove acquisition success or any physical performance claim.
