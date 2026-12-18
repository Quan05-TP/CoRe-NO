"""Fit one source-only model per family, arm and seed, then forecast raw views.

Run from research423 with separate output directories for each layout.
python -m ident.zero CACHE PURE OUT --layout dense --slot 0 --steps 2048 --budget 90

The three climate forecasts share one fit and weight file. When adding fit
costs, count each metadata 'fit' once. Neural checkpoint selection uses only
the final eighth of each source's training objects. Climate sources share the same three-year blocks.
"""
import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import classical, neural, panels, response, runner, transfer


ARMS = runner.BASE + ("Resolve",)


def _split(cache, layout, family):
    x, y = transfer.source(cache, layout, family)
    sources = [t for t in panels.TASKS if t not in transfer.FOLDS[family]]
    per, rem = divmod(len(x), len(sources))
    # Each consecutive block has one object from every source in hash order.
    keep = 7 * per // 8
    cut = keep * len(sources)
    if rem or cut < 6 or cut >= len(x) or per % 8:
        raise ValueError("insufficient balanced sources")
    info = dict(sources=sources, train_per_source=keep, validation_per_source=per-keep,
                n_train=cut, n_validation=len(x)-cut,
                source_sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest())
    return (x[:cut], y[:cut], x[cut:], y[cut:]), info


def _query(pure, layout, task):
    if not (pure/layout/"EXTERIOR_ONLY").is_file():
        raise ValueError("require raw exterior export")
    path = pure/layout/(task+".test.npz")
    if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
        raise ValueError("missing or linked raw inputs")
    raw = path.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as packet:
        if sorted(packet.files) != ["group", "x"]:
            raise ValueError("raw inputs must contain only x and group")
        x, group = packet["x"], packet["group"]
    mask = panels.sensor(layout)
    if (group.ndim != 1 or len(group) < 2 or group.dtype.kind != "U"
            or len(set(group)) != len(group) or not all(g.strip() for g in group)
            or x.shape != (len(group), 3, 20, 20) or not (x[:, 1] == mask).all()
            or x[:, 0, ~mask].any() or x[:, 2, ~mask].any()):
        raise ValueError("invalid groups, mask or hidden data in "+path.name)
    xn, location, scale = transfer.views(x)
    return xn, location, scale, hashlib.sha256(raw).hexdigest()


def _partition(x, nfolds, seed):
    """Group the seven retained blocks, including synchronized climate months."""
    if len(x) % 7:
        raise ValueError("need seven equal source blocks")
    blocks = torch.randperm(7, generator=torch.Generator().manual_seed(seed)) % nfolds
    return blocks.repeat_interleave(len(x)//7).to(x.device)


def _fit(args, arm, seed, data):
    x, y, vx, vy = data
    runner.sync(x.device)
    start = runner.now()
    history = []
    if arm in neural.ARMS:
        model, history = runner.learn(arm, x, y, vx, vy, seed, args.steps, args.batch)
        params = sum(p.numel() for p in model.parameters())
    elif arm in classical.ARMS:
        model = classical.fit(arm, x, y, _partition(x, 3, 7319))
        params = model.params
    elif arm == 'Adaptive':
        from . import adaptive
        model = adaptive.fit(x, y)
        params = model.params
    else:
        model = response.fit(arm, x, y, seed, _partition(x, 4, seed))
        params = model.params
    runner.sync(x.device)
    elapsed = runner.now()-start
    if elapsed > args.budget:
        raise RuntimeError(f"{arm} fit exceeded cap {elapsed:.3f} > {args.budget}")
    meta = dict(arm=arm, seed=seed, params=int(params), seconds=elapsed, budget=args.budget,
                steps=args.steps if arm in neural.ARMS else 0, validation=history,
                batch=args.batch if arm in neural.ARMS else 0)
    return model, meta


@torch.no_grad()
def _predict(arm, model, x, location, scale):
    runner.sync(x.device)
    start = runner.now()
    parts = []
    for batch in x.split(64):
        if arm in neural.ARMS:
            z = model(batch)[:, 5:15, 5:15].reshape(len(batch), 100)
        else:
            z = model.predict(batch)
        parts.append(z)
    pred = (torch.cat(parts).cpu().numpy()*scale + location).astype("f4")
    elapsed = runner.now()-start
    if pred.shape != (len(x), 100) or not np.isfinite(pred).all():
        raise ValueError("invalid physical prediction")
    return pred, elapsed


def _fold(args, family, seed, device):
    layout = args.layout
    data, info = _split(args.cache, layout, family)
    data = tuple(torch.as_tensor(a, device=device) for a in data)
    fitted = []
    # Finish and save all fits for this fold before opening any held-out input.
    for arm in args.arms:
        key = f"{family}.{arm}.{seed}"
        print("start", key, flush=True)
        model, row = _fit(args, arm, seed, data)
        rel = f"weights/{key}.pt"
        with (args.out/rel).open("xb") as f:
            torch.save(model.state_dict() if arm in neural.ARMS else model, f)
        row.update(info, fold=family, fit=key, layout=layout, weight=rel,
                   weight_sha256=panels.digest(args.out/rel))
        fitted.append((model, row))
        print("fit", key, round(row["seconds"], 3), flush=True)
    for task in transfer.FOLDS[family]:
        xn, location, scale, pin = _query(args.pure, layout, task)
        if not np.array_equal(xn[0, 1:], data[0][0, 1:].cpu().numpy()):
            raise ValueError("source and pure sensor layouts differ")
        tx = torch.as_tensor(xn, device=device)
        for model, row in fitted:
            arm = row["arm"]
            pred, elapsed = _predict(arm, model, tx, location, scale)
            meta = dict(row, task=task, panel=pin, inference=elapsed)
            name = f"{task}.{arm}.{seed}.npz"
            with (args.out/"forecast"/name).open("xb") as f:
                np.savez(f, pred=pred, meta=np.array(json.dumps(meta, allow_nan=False)))
        print("forecast", task, seed, flush=True)


def work(args):
    seed = runner.SEEDS[args.slot]
    device = torch.device(args.device)
    if (args.steps < 1 or not 1 <= args.batch <= 128 or not np.isfinite(args.budget)
            or args.budget <= 0 or len(set(args.families)) != len(args.families)):
        raise ValueError("invalid steps, batch, budget or repeated families")
    if args.cache.resolve() == args.pure.resolve():
        raise ValueError("provide separate raw inputs")
    torch.set_num_threads(1)
    if device.type == "cuda":
        if torch.cuda.device_count() != 1:
            raise ValueError("expose a single GPU per worker with CUDA_VISIBLE_DEVICES")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(71)
        demo = torch.rand(64, 3, 20, 20, device=device)
        obs = torch.rand(64, 100, device=device)
        runner.learn("MLP", demo, obs, demo, obs, seed, 4, 32)
    for sub in ("forecast", "weights"):
        (args.out/sub).mkdir(parents=True, exist_ok=True)
    for family in args.families:
        _fold(args, family, seed, device)
    print("complete", args.slot, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("pure", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=runner.BASE + response.ARMS + ("Adaptive",))
    p.add_argument("--layout", required=True, choices=("dense", "sparse"))
    p.add_argument("--slot", required=True, type=int, choices=range(len(runner.SEEDS)))
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--budget", type=float, default=90.)
    p.add_argument("--families", nargs="+", choices=tuple(transfer.FOLDS),
                   default=tuple(transfer.FOLDS))
    work(p.parse_args(argv))


if __name__ == "__main__":
    main()
