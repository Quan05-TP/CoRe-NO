# Reproducing the 72 SNIST fits

[Source and license](https://github.com/LukasMosser/SNIST/tree/a9fadf4a4ff1d0570cf02ed09116e025348f4a0f) · [Protocol](RECORD472.md) · [Implementation](shot472.py) · [Entrypoint](launch479.py) · [Results](RUN473.md)

## Verify the delivered records

With Python and a checkout, run `python -B -m infer60.verify478` from the repository root. It verifies the 21 included result manifests and the 57 referenced aggregate files. The original cluster workspace can additionally be checked with `--cluster /path/to/that/workspace`. Only the original workspace has the exact six publication marks and the original fitted artifacts. This check is distinct from retraining. Training durations are part of the fit receipts.

## Train in a separate output root

The foreground driver calls the same H466, H472 and H473 modules as the original cluster run. It is a convenience wrapper added after the experiment. Its audit mode checks existing fits, without downloading or scoring. The four execution stages are kept separate so the held-out velocities can be left unavailable until the prediction manifest is externally recorded. Nothing is pushed automatically.

Use two nodes with four visible NVIDIA A800 GPUs per node, Python 3.10, the repository on PYTHONPATH and a fresh shared working directory on storage supporting hard links. Physical GPU indices 0 through 3 on each node must be allocated to this job. For a job scheduler with remapped visible devices, keep the scheduler's device rules and adapt the local worker mapping before use. The original image reported Python 3.10.12, PyTorch 2.1.0a0+32f93b1, CUDA 12.2, cuDNN 8905, NumPy 1.22.2, SciPy 1.11.1 and h5py 3.16.0. The project imports also require requests. Use the same scientific stack and no Python optimization flags. Even small numerical changes in development statistics may cause the pinned H466 checksum to differ. Investigate such differences before making a new, separately recorded dataset commitment. Never borrow the original test digest for a different fit.

In the commands below use the same shared output root on both hosts. The first command on node zero downloads the two training files and the three test input files via the GitHub blob endpoint. It validates blob IDs and checks the networks using synthetic inputs. It does not request test velocities.

```bash
export PYTHONPATH="/path/to/CoRe-NO:${PYTHONPATH:-}"
cd /path/to/fresh/shared/run
python -B -m infer60.launch479 prepare
```

Run the two commands concurrently, one on each allocated host after preparation finishes.

```bash
# node zero
python -B -m infer60.launch479 fit --node 0
# node one
python -B -m infer60.launch479 fit --node 1
```

After both return successfully, use node zero.

```bash
python -B -m infer60.launch479 seal
python -B -m infer60.launch479 audit
```

Record the resulting `shot472a/sealed.json` and its SHA-256 externally before requesting test data. The driver checks the supplied digest against the local fit records and predictions. It cannot verify the external publication itself. Supply that run's verified digest as an argument.

```bash
python -B -m infer60.launch479 score --published "$COMMITTED_SHA256"
```

Read `depth473a/contrast.csv`, `scores.csv`, `layers.csv`, `paired.csv` and `probes.csv` under the score folder. Do not merge the three public noise variants as three independent subject sets. Every worker log uses exclusive creation. Preserve a failed run for diagnosis and use a new run root to start over. No raw data, source credentials or model weights are included in the GitHub receipts. Cross-host contention and the elapsed-time schedule make a byte-identical training rerun unlikely. The post hoc factorial and the other physical systems have separate protocols.
