"""Optional common-prior GPU arm for a future run. Never invoked by the CPU replay."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from evolve import clockfit, panel
from latent import common, signed, base

ARMS = common.CONTROLS + ("Observer",) + signed.NAMES


def build(arm, mask):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in signed.NAMES:
        return signed.build(arm, mask)
    return common.build(arm, mask)


def joint(y, target):
    """Equal relative field and increment errors, with one common fixed floor."""
    err = y-target
    def rms(v):
        return v.flatten(1).square().mean(1).sqrt()
    def relative(e, t):
        return rms(e)/rms(t).clamp_min(.05)
    return .5*(relative(err, target)+relative(err[:,1]-err[:,0], target[:,1]-target[:,0])).mean()


def choose(initial, trained, vx, vy):
    with torch.no_grad():
        initial.eval()
        trained.eval()
        scores = torch.stack([joint(m(vx), vy) for m in (initial, trained)])
    if not scores.isfinite().all():
        raise FloatingPointError("nonfinite validation")
    pick = int(scores.argmin())
    return (initial, trained)[pick], pick, scores.tolist()


def fit(arm, seed, arrays, cap=12.):
    # The existing clock measures accepted updates only. This function also
    # retains and validates the untrained model. Run one worker per process.
    x, y, vx, vy = arrays
    with torch.cuda.device(x.device), torch.backends.cudnn.flags(allow_tf32=False):
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.manual_seed(seed)
            zero = build(arm, panel.MASK).to(x.device)
            group = SimpleNamespace(ARMS=ARMS, build=build)
            with patch.multiple(clockfit, net=group, _loss=base.loss, _rmse=joint):
                trained, history, meta = clockfit.fit(arm, *arrays, panel.MASK, seed, cap=cap)
            chosen, k, scores = choose(zero, trained, vx, vy)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
    for row in meta["checks"]:
        row["joint"] = row.pop("rmse")
    meta["updated_best_joint"] = meta.pop("best_rmse")
    meta["updated_best_step"] = meta.pop("best_step")
    meta.update(selected_step=meta["updated_best_step"] if k else 0,
                validation=[scores[0],*history], selected_joint=scores[k])
    return chosen, meta


def source_data(public, target, split):
    """Load only the other two families. No test or target arrays are opened."""
    import numpy as np
    groups = []
    pins = json.loads((public/"manifest.json").read_bytes())
    used = {}
    for family in panel.TASKS:
        if target == family:
            continue
        key = f"{family}.{split}.npz"
        if panel.sha(public/key) != pins[key][1]:
            raise ValueError("inconsistent input")
        used[key] = pins[key][1]
        with np.load(public/key, allow_pickle=False) as z:
            obs = z["readings"].astype(float)
            mu = obs[:, -1:].mean(2, keepdims=True)
            sd = np.sqrt(((obs-mu)**2).mean((1,2),keepdims=True)).clip(1e-8)
            x = np.zeros((len(obs),5,20,20), np.float32)
            x[:,:,panel.MASK] = (obs-mu)/sd
            groups.append((x, ((z["y"]-mu)/sd).astype("f4")))
    return [np.concatenate(pair) for pair in zip(*groups)], used


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("public", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("slot", type=int, choices=range(8))
    a = p.parse_args()
    if torch.cuda.device_count() != 1:
        raise ValueError("one visible GPU per process")
    import time
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    for target in panel.TASKS:
        train, p1 = source_data(a.public, target, "train")
        val, p2 = source_data(a.public, target, "val")
        data = [torch.as_tensor(v, device="cuda") for v in train+val]
        for i in range(len(ARMS)):
            arm = ARMS[(i+a.slot)%len(ARMS)]
            stem = f"{target}.{arm}.{a.slot}"
            start = time.perf_counter()
            m, info = fit(arm, a.slot, data)
            torch.cuda.synchronize()
            info["wall_including_zero"] = time.perf_counter()-start
            path = a.out/(stem+".pt")
            with path.open("xb") as f:
                torch.save(m.state_dict(), f)
            info.update(sha256=panel.sha(path), inputs={**p1, **p2}, task=target,
                        driver=panel.sha(__file__))
            with (a.out/(stem+".json")).open("x") as f:
                json.dump(info, f)
            print(stem, info["selected_step"], flush=True)
