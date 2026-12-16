"""Matched exposure and wall-clock training on ATLAS source splits only."""
import hashlib
import json
import math
import time

import torch

from atlas import train
from atlas.episodes import reveal, uniform
from .batch import train_batch, validation_batches, source_stream


VARIANTS = {"Response", "Direct", "Unpaired", "NoInnovation", "PairTNP"}


def build_model(row, streams, device):
    """Recreate both trainable weights and any source-only anchor statistics."""
    task = row["task"]
    if row['model'] in ('DriverRidge','DriverPRESS'):
        from .model import DriverRidge
        return DriverRidge(press=row['model']=='DriverPRESS').to(device)
    if row["model"] in VARIANTS:
        from .model import ResponseOperator
        model = ResponseOperator(variant=row["model"]).to(device)
        if row["track"] == "single" and row.get("anchor", True):
            model.fit_anchors(streams.train[task], streams.norm[task])
        return model
    # Remove the ATLAS acquisition wrapper and its unused trainable head.
    return train.build(dict(row, track="single"), row["config"],
                       streams.train.get(task), device).model


def _backward(model, sample, row):
    """Accumulate one optimizer update, releasing each mask's graph in turn."""
    b, y, sy, mask, added = sample
    masks = (mask, mask | added) if sy.size(1) else (mask,)
    native = row.get("objective") == "native"
    if hasattr(model, "nested") and len(masks)>1:
        results = model.nested(b,sy,masks)
        loss = sum(train.error(r,y,b).mean()+r["aux"] for r in results)/len(results)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training objective")
        loss.backward()
        return loss.detach()
    total = y.new_zeros(())
    for visible in masks:
        result = model(reveal(b, sy, visible, acquisition=False))
        loss = train.error(result, y, b).mean()
        if native or row["model"] in VARIANTS:
            loss = loss + result.get("aux", 0.)
        if native and "nll" in result:
            loss = loss + .1 * result["nll"](y)
        loss = loss / len(masks)
        total = total + loss.detach()
        loss.backward()
        del result, loss
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite training objective")
    return total


@torch.no_grad()
def validate(model, streams, row):
    """Macro-average domain means of per-object normalized RMSE."""
    training = model.training
    model.eval()
    scores = {task: [] for task in streams.tasks}
    try:
        for task, b, y, sy in validation_batches(streams, row):
            # K0 and K16 coincide on a system without optional readings.
            pair = []
            for count in ((0, 16) if sy.size(1) else (0,)):
                pred = model(reveal(b, sy, uniform(sy, count), acquisition=False))
                pair.append(train.error(pred, y, b).sqrt())
                del pred
            scores[task].append(torch.stack((pair[0], pair[-1]), dim=1))
    finally:
        model.train(training)
    domains = {}
    for task, batches in scores.items():
        if not batches:
            raise ValueError(f"empty validation domain {task}")
        values = torch.cat(batches)
        k0, k16 = values.double().mean(dim=0).tolist()
        if not math.isfinite(k0) or not math.isfinite(k16):
            raise FloatingPointError(f"nonfinite validation in {task}")
        domains[task] = dict(K0=k0, K16=k16, n=len(values))
    k0, k16 = (sum(d[k] for d in domains.values()) / len(domains) for k in ("K0", "K16"))
    return dict(val=k16, val_K16=k16, val_K0=k0, by_domain=domains)


def _rate(lr, progress):
    warmup = min(1., max(.01, progress / .05))
    decay = max(0., min(1., (progress - .05) / .95))
    return lr * warmup * (.5 + .5 * math.cos(math.pi * decay))


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit(row, root, out, device):
    """Train one row. A receipt commits its selected weights atomically.

    Timed runs include initialization, stream normalization, all validations
    and checkpoint writes. The deadline is checked between indivisible updates
    and evaluations. Never silently treat a safety limit as a completed run.
    """
    start = time.monotonic()
    device = torch.device(device)
    key, budget = row["id"], row["budget"]
    steps, seconds = int(row["steps"]), float(row["seconds"])
    checks, lr = int(row["validation_count"]), float(row["lr"])
    if budget not in ("steps", "time") or not 0 < checks <= steps:
        raise ValueError("invalid budget or validation count")
    if not (0 < seconds < math.inf and 0 < lr < math.inf):
        raise ValueError("invalid wall cap or learning rate")
    if not key or "/" in key or "\\" in key or key in (".", ".."):
        raise ValueError("invalid run id")
    weights, done = out/"weights"/(key+".pt"), out/"done"/(key+".json")
    for path in (weights, done):
        path.parent.mkdir(parents=True, exist_ok=True)
    spec = hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if done.exists():
        result = json.loads(done.read_text(encoding="utf8"))
        if result.get("spec_sha256") != spec or result["sha256"] != _digest(weights):
            raise ValueError(f"run id reused or checkpoint damaged: {key}")
        return result

    def elapsed():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.monotonic() - start

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train.seed_all(int(row["seed"]))
    streams = source_stream(root, row, device)
    try:
        model = build_model(row, streams, device)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=.01) if params else None
        setup = elapsed()
        if setup >= seconds:
            raise TimeoutError(f"{key}: preprocessing exhausted the wall cap")
        if opt is None:  # Closed-form estimators finish during construction.
            checks = 1
        step, history, best = 0, [], None
        validation_s = 0.
        spent, rate, last_loss = setup, None, None
        while len(history) < checks:
            if opt is not None:
                if spent >= seconds:
                    # A complete validation can consume the remainder of a
                    # timed run. Keep its score and actual number of checks.
                    if budget == "time" and step and history:
                        break
                    raise TimeoutError(f"{key}: wall cap before completion at step {step}")
                if step >= steps:
                    raise RuntimeError(f"{key}: step safety limit before wall budget")
                progress = step / steps if budget == "steps" else spent / seconds
                rate = _rate(lr, progress)
                for group in opt.param_groups:
                    group["lr"] = rate
                opt.zero_grad(set_to_none=True)
                last_loss = _backward(model, train_batch(streams, row, step), row)
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                step += 1
                spent = elapsed()
                # Reserve the previous check's cost in wall-clock mode. For
                # matched exposure, validate at the same exact update numbers.
                if budget == "steps":
                    if step * checks < (len(history) + 1) * steps:
                        continue
                elif spent + validation_s < seconds * (len(history) + 1) / checks:
                    continue
            scores = validate(model, streams, row)
            if best is None or scores["val"] < best["val"]:
                train.save(model.state_dict(), weights)
                best = dict(best_step=step, **scores)
            end = elapsed()
            validation_s = end - spent
            history.append(dict(step=step, seconds=end, validation_seconds=validation_s,
                                lr=rate, loss=None if last_loss is None else last_loss.item(),
                                **scores))
            spent = end
        digest = _digest(weights)
        duration = elapsed()
        result = dict(key=key, id=key, model=row["model"], config=row["config"],
                      track=row["track"], task=row["task"], seed=int(row["seed"]),
                      domains=list(row["domains"]), lr=lr, budget=budget,
                      objective=row.get("objective", "mse"), steps=step, updates=step,
                      step_limit=steps, cap_seconds=seconds, seconds=duration,
                      setup_seconds=setup, overrun_seconds=max(0., duration-seconds),
                      requested_checks=int(row["validation_count"]), checks=len(history),
                      history=history, **best,
                      params=sum(p.numel() for p in params), sha256=digest, spec_sha256=spec,
                      peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        train.write(result, done)
        return result
    finally:
        for split in (streams.train, streams.val):
            for cases in split.values():
                cases.load.cache_clear()
