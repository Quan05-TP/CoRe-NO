"""Independent replay of primary points from immutable packets with NumPy.

Run only on the scoring host. No dependency on experiment code. This checks
the two norms, every reader, every selector, every seed and all seven panels
at the primary distance. The bootstrap and design are not re-estimated.
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np


PANELS = ("Maze", "Plume", "Rolls", "Phase", "Forced", "Shock", "Gravity")
WEIGHTS = (2, 2, 2, 2, 2, 1, 1)


def read(file, expected):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(str(file))
    if file.suffix == ".json":
        return json.loads(data)
    if file.suffix == ".csv":
        return list(csv.DictReader(io.StringIO(data.decode("utf8"))))
    packet = np.load(io.BytesIO(data), allow_pickle=False)
    if isinstance(packet, np.ndarray):
        return packet
    with packet as z:
        return {k: z[k] for k in z.files}


def error(a):
    x = a.astype(np.float64)
    center = x - x.mean(-1, keepdims=True)
    return np.stack([np.linalg.norm(v, axis=-1) / 4 for v in (center, x)], axis=-1)


def replay(root, receipt):
    decision = read(root / "brief59a/decision.json", receipt)
    split = read(root / "split59a/manifest.json", decision["split"])
    orders = root / "orders59a"
    policy = read(orders / "locked.json", decision["lock"])
    fore = root / "fore59a"
    ledger = read(fore / "sealed.json", decision["seal"])
    assert ledger["locked"] == decision["lock"] and ledger["split"] == decision["split"]
    assert policy["pilot"] == split["pilot"]
    names = ledger["readers"]
    plans = policy["orders"] + policy["variance"] + ["Uniform", "Matched", "Hindsight"]
    assert (len(names), names[0], len(plans), plans[0]) == (74, "Gradient", 58, "Slack")
    assert ledger["sensors"][0] == "Even"
    seen = set()
    total = 0
    err_max = 0.
    changes, max_gap = 0, 0.
    for offset, clock in ((0, "time"), (4, "fixed")):
        folder = root / "risk59a" / str(offset)
        risk = read(folder / "ledger.json", decision["tests_used"][offset])
        assert risk["tag"] == "gap14" and risk["clock"] == clock
        table = read(folder / "scores.csv", risk["scores"])
        recorded = {(r["panel"], r["view"], r["method"]): r for r in table}
        assert len(recorded) == len(table)
        macro = {}
        for panel, weight in zip(PANELS, WEIGHTS):
            target = read(root / "answer59a" / (panel + ".npz"), split["panels"][panel]["answer"])
            y = target["y"].astype(np.float64)
            rows = np.arange(len(y))
            norm = error(y).sum(axis=0)
            var = read(orders / "variance" / (panel + ".npz"), policy["rule"][panel])["choice"][2]
            group = {}
            cached = {}
            for seed in range(8):
                sub = Path(clock) / str(seed)
                h = policy["runs"][seed]["stage"][clock]["files"][panel]
                chosen = read(orders / sub / (panel + ".npz"), h)["choice"][2]
                actions = np.column_stack((chosen, var))
                assert np.all(actions[:, plans.index("Even")] == 0)
                move = actions[:, 0]
                freq = np.bincount(move, minlength=6) / len(y)
                def accumulate(view, key, value):
                    group.setdefault((view, key), []).append(value / norm)
                for method in names:
                    z = panel + "_" + method + ".npy"
                    path = (sub / z).as_posix() if method in policy["readers"] else "reference/" + z
                    if path not in cached:
                        pred = read(fore / path, ledger["files"][path])[2]
                        e = error(pred - y[:, None, :])
                        seen.add(path)
                        if path.startswith("reference/"):
                            cached[path] = e
                    else:
                        e = cached[path]
                    accumulate("adaptive", method, e[rows, move].sum(0))
                    accumulate("constant", method, e[:, 0].sum(0))
                    if method == "Gradient":
                        for j, name in enumerate(plans[:-3]):
                            accumulate("decision", name, e[rows, actions[:, j]].sum(0))
                        accumulate("decision", "Matched", freq @ e.sum(0))
                        accumulate("decision", "Uniform", e.sum(0).mean(0))
                        # Hindsight minimizes spatial loss. Ties can have different
                        # full loss (e.g. two constant patches). Require numerical
                        # agreement on all six costs, use the original GPU tie order
                        # for this excluded, non-deployable diagnostic only.
                        check = read(root / "reduce59a" / sub / (panel + ".npz"),
                                     risk["slots"][panel][seed])
                        gpu = check["full"][2, :, :, 0, :]
                        np.testing.assert_allclose(e, gpu, rtol=5e-11, atol=2.e-12)
                        cpu_index = e[..., 0].argmin(1)
                        gpu_index = gpu[..., 0].argmin(1)
                        eps = np.finfo(np.float64).eps
                        diff = e[rows, gpu_index, 0] - e[rows, cpu_index, 0]
                        assert np.all(diff <= 128 * eps * e[..., 1].max(1))
                        changes += int((cpu_index != gpu_index).sum())
                        max_gap = max(max_gap, float(diff.max()))
                        accumulate("decision", "Hindsight", e[rows, gpu_index].sum(0))
            for k in group:
                group[k] = np.stack(group[k])
                macro[k] = macro.get(k, 0.) + weight * group[k] / 12.
            for key, data in [(panel, group)] + ([("Macro", macro)] if panel == PANELS[-1] else []):
                for (view, name), vals in data.items():
                    r = recorded[key, view, name]
                    got = np.r_[vals.mean(0), vals[:, 0]]
                    want = np.array([r["spatial"], r["full"]] + [r["seed"+str(i)] for i in range(8)], float)
                    np.testing.assert_allclose(got, want, rtol=5e-11, atol=2e-12)
                    err_max = max(err_max, float(np.max(np.abs(got-want))))
                    total += got.size
        print("verified", clock, total, err_max, flush=True)
    assert seen == set(ledger["files"]) and len(seen) == 6818 and total == 32960
    print("hindsight_only_different_actions", changes, "max_spatial_gap", max_gap)
    print("files", len(seen), "values", total, "max_abs_diff", err_max)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), sys.argv[2])
