"""Foreground reproduction of H472/H473. Run in a fresh shared data directory."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

DATA = Path("profiles466a")
FIT = Path("shot472a")
TRUTH = DATA / "test_velocities.npy"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(module, args, name, device=""):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    path = FIT / (name + ".log")
    with path.open("xb") as log:
        print("starting", module, name, flush=True)
        subprocess.run([sys.executable, "-Bu", "-m", "infer60." + module, *args],
                       check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    print("finished", name, flush=True)


def worker(index):
    call("shot472", [str(FIT), ".", str(index)], f"replay_worker_{index}", str(index % 4))


def audit():
    from . import shot472 as m
    doc = json.loads((FIT / "sealed.json").read_text())
    records = [m.record(FIT, i, *j) for i in range(8) for j in m.jobs(i)]
    require(doc["records"] == records and len(records) == 72, "record mismatch")
    require(doc["source"] == m.e.LOCK == digest(DATA / "sealed.json"), "train checksum")
    require(doc["inputs"]["sha"] == digest(FIT / "kernels.npz"), "analytic predictions")
    for k, stamp in doc["inputs"]["source"].items():
        require(digest(DATA / (k + ".npy")) == stamp, k)
    return digest(FIT / "sealed.json")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "fit", "seal", "audit", "score"))
    cli.add_argument("--node", type=int, choices=(0, 1))
    cli.add_argument("--published", help="SHA-256 of your externally recorded sealed.json")
    args = cli.parse_args()
    require(sys.flags.optimize == 0 and not os.environ.get("PYTHONOPTIMIZE"), "checks require debug assertions")
    if args.phase in ("prepare", "fit", "seal"):
        require(not TRUTH.exists(), "held-out targets exist, use a fresh root")
    if args.phase == "prepare":
        require(not DATA.exists() and not FIT.exists(), "use a fresh root")
        FIT.mkdir()
        call("profiles466", ["."], "replay_source")
        call("shot472", [str(FIT), ".", "proof"], "replay_proof")
        call("shot472", [str(FIT), ".", "prepare"], "replay_prepare")
    elif args.phase == "fit":
        require(args.node is not None and (FIT / "inputs.json").exists(), "provide --node after prepare")
        require(not (FIT / "sealed.json").exists(), "already sealed")
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4 * args.node, 4 * args.node + 4)))
    elif args.phase == "seal":
        call("shot472", [str(FIT), ".", "summary"], "replay_summary")
        print("Prediction SHA-256", audit())
    elif args.phase == "audit":
        print("Verified 72 fits and common inputs", audit())
    else:
        require(args.published is not None and len(args.published) == 64, "provide --published")
        require(not TRUTH.exists() and not Path("depth473a").exists(), "score already opened")
        mark = FIT / "published.sha"
        require(not mark.exists() and audit() == args.published, "wrong or existing commitment")
        with mark.open("x", encoding="ascii") as f:
            f.write(args.published + "\n")
        call("depth473", ["."], "replay_score")


if __name__ == "__main__":
    main()
