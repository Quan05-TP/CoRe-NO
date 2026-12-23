"""Production-sized GPU checks on synthetic development rows only.

Each run uses a new seed and an ordinary training timer. It saves no
weights, responses, scores or selections. Never call on deployment data.
"""
from pathlib import Path
import json
import gc
import sys
import tempfile
import time

import torch

from . import compare as B, supply, validate, lock, run as U

PROBES = ("Adapted.Recurrent", "Revelation", "Polarity", "Accord", "Sharing", "Crest")
SEED = 848723


def single(d, arm, mode, seed, temporary):
    start = time.monotonic()
    model, selected, fixed, record = B.train(arm, mode, d, seed, seconds=B.CAP, fixed=B.FIXED)
    B.check(record, seed, mode, arm)
    seconds = next(t for k, t, _, _ in record["checks"] if k == B.FIXED)
    u = torch.cat([a[:13] for a, y in d["dev"]])
    values = validate.forecast(model, u, arm, d)
    model.load_state_dict(fixed)
    values["early"] = B.forecast(model, u).cpu().numpy()
    shape = {k: (len(u), *s[1:]) for k, s in lock.outputs(arm).items()}
    p = temporary / (U.D.name(seed, mode, arm) + ".npz")
    U.npfile(p, values)
    lock.arrays(p, shape)
    return dict(arm=arm, mode=mode, seed=seed, steps=record["steps"],
                fixed_s=seconds, spare_s=B.CAP-seconds, peak_bytes=record["peak"],
                fit_s=record["funding"], total_s=time.monotonic()-start)


def smoke(sim, pack, pin):
    if set(PROBES) - set(B.NEURAL) or set(range(SEED, SEED+len(PROBES))) & set(B.SEEDS+B.XSEEDS):
        raise ValueError("probe design")
    torch.set_num_threads(1)
    supply.check(sim, pack, pin)
    print(json.dumps(dict(stock=pin, device=torch.cuda.get_device_name(0), torch=torch.__version__)),
          flush=True)
    with tempfile.TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        for i, mode in enumerate(B.MODES):
            d = supply.data(sim, pack, mode)
            if sum(len(a) for a, y in d["fit"]) != 292608:
                raise ValueError("fit population")
            for j in range(i, len(PROBES), len(B.MODES)):
                gc.collect()
                print(json.dumps(single(d, PROBES[j], mode, SEED+j, Path(tmp)), allow_nan=False),
                      flush=True)
            del d
    print("complete", len(PROBES), flush=True)


if __name__ == "__main__":
    smoke(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
