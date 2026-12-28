# Rerun the exterior prediction error study

[Prospective rules](WITNESS_TEST.md) · [Source and budget](RUN.md) · [Study model](witness.py)

On the collection host, use the historical proof tree described in [CUT_RUN](CUT_RUN.md).
Call `python -m reach53.witness_data WORK/h53/witness MODE` for header, public, thermal and assemble, in order.
The thermal mode can run concurrently. The input manifest for this run has SHA-256
`97964f06ee33e5ccb08113a56f943ff9f45645a99c83a0005fb1c480a7a8d33c`.
Compressed containers can vary between library versions. Preserve the hashes from your own collection.
There are 345 records and 5,431 windows before applying the 12 layouts. All 100 initial
pressure and 152 smoke arrays were distinct, with no exact matches among 2,327 and 1,264
earlier hashes respectively. The 45 initial density sections and 45 five-frame blocks
were each distinct. No earlier density sections were in that hash comparison. The two
thermal mesh checks reached relative increment differences of 0.00000351 and 0.001535.

The last measured change in each directional chart is divided by the RMS of all
measured changes with a small stabilizer. Independently remove the terminal slice
before normalizing a prior from the earlier readings. Each chart predicts its terminal
exterior change, which is converted to the units of the full packet. The innovation
is its discrepancy from the actual observation. A learned transfer uses this signed
innovation and terminal spatial differences. No interior truth enters either chart
at inference. NoWitness drops the explicit exterior prediction loss. Its discrepancy
can still become a learned feature. Magnitude permits the final readings to multiply
each lead by a positive scalar. NoLate only uses the earlier readings for the
prediction. A comparison with NoLate changes the information used, so it is diagnostic.

Transfer only manifest.json, *Public.npz and *Sources.json to an empty DATA folder.
Use the same BASE, MORE folders as the H53 main run with source tensors and all
42 neural readers. The PREVIOUS directory contains the preceding completed lane
logs on the same devices. Run these commands with one matching device per slot
S from 0 to 7. Set OMP, MKL and OpenBLAS thread counts to one. The second command
can wait on the first. Capture stdout and stderr for both.

```sh
python -Bu -m reach53.witness_fit TRAIN S PREVIOUS BASE >TRAIN/laneS.log 2>&1
python -Bu -m reach53.witness_blind BLIND S TRAIN DATA BASE MORE >BLIND/laneS.log 2>&1
```

For each PANEL in Wave, Rolls, Plume, Interface3D, run the first command below
once on CPU. Run seal once after these jobs and all eight inference lanes succeed.
Commit the printed SHA before releasing the four *Answer.npz files into ANSWERS.
Scoring verifies that the entire ledger can be rebuilt byte for byte.

```sh
python -Bu -m reach53.witness_blind BLIND classic PANEL DATA
python -Bu -m reach53.witness_blind BLIND seal TRAIN DATA BASE MORE
python -Bu -m reach53.witness_score OUT BLIND TRAIN DATA BASE MORE ANSWERS SHA
```

The per-record density sums are kept for the two alternative clusterings. All
readers use the same groups. Report costs for one optimization path per fit.
Do not count archived training as new work or sum the two checkpoint rows.
