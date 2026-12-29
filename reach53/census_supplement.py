"""Post-commitment spatial controls with independent prediction receipts."""
import sys
from pathlib import Path
import numpy as np
import torch

from . import archive as ar
from . import horizon_forecast as hf, horizon_stats as hs, horizon_reduce as hr
from . import horizon_orders as ho
from .aperture import GAPS
from .aperture_fit import CLOCKS
from .budget import configure
from .census_spatial import NAMES, Spatial
from .census_study import DESIGN, PICKS, PANELS, PRNG, POLICIES, UNITS, FAMILIES, CONTRAST
from .census_train import loader, path
from .census_fit import SEEDS
from .frontier_train import restore
from .evaluate import await_fit
from .horizon_report import table
from .span_score import rows

FULL = DESIGN.readers + NAMES
BATCH = 256


def compare(which):
    assert which in hs.VIEWS[1:]
    groups = {k: (k,) for k in NAMES}
    groups.update(NewEnvelope=NAMES, OldEnvelope=DESIGN.readers[1:], ExtendedEnvelope=FULL[1:])
    return FULL, groups


def fit_record(root, name, slot, order):
    seed = SEEDS[slot]
    proof = order["runs"][slot]["reader"]["Census"]
    c = path(root, "Census", slot)
    assert ar.stamp(c) == proof["meta"]
    original = loader(c, "Census", slot, seed, True)
    file = root / "spatial55a" / "fit" / f"{name}_{slot}.json"
    doc = loader(file, name, slot, seed, True)
    for key in ("actions", "source"):
        assert doc[key] == original[key]
    for key in ("draw", "seed", "batch", "lr", "limit", "steps"):
        assert doc["stats"][key] == original["stats"][key]
    return file, doc


@torch.no_grad()
def forecast(root, slot, split, lock):
    configure()
    assert slot in range(8) and torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name()
    await_fit(root / "spatial55a" / f"lane{slot}.log", slot, timeout=15000)
    order = hf.confirm(root / "orders55a", root / "pilot55a", lock, DESIGN)
    meta = ar.get(root / "split55a" / "manifest.json")
    panels = {}
    recorded = {}
    for p in PANELS:
        a, b, h = hf.inputs(root / "pilot55a", root / "extra55a", p, DESIGN)
        assert h == meta["panels"][p]["extra"]
        panels[p] = torch.from_numpy(hf.packets(a, b)).cuda()
        recorded[p] = h
    for name in NAMES:
        path_, doc = fit_record(root, name, slot, order)
        for tick in CLOCKS:
            folder = root / "matrix55a" / tick / str(slot)
            model = restore(Spatial(name), path_, tick)
            hashes = {}
            for p, values in panels.items():
                result = torch.cat([model(x) for x in values.split(BATCH)])
                y = result.cpu().numpy().reshape(hf.shape(p, DESIGN))
                hashes[p] = hf.save(folder / f"{p}_{name}.npy", y)
            ar.put(folder / (name + ".json"), dict(model=doc["file"], order=lock, split=split,
                input=recorded, name=name, tick=tick, slot=slot, outputs=hashes))
            print("forecast", name, slot, tick, flush=True)
            del model
    print("end", slot, flush=True)


def seal(root, split, lock):
    folder = root / "matrix55a"
    order = hf.confirm(root / "orders55a", root / "pilot55a", lock, DESIGN)
    meta = ar.get(root / "split55a" / "manifest.json")
    inputs = {p: meta["panels"][p]["extra"] for p in PANELS}
    files = {}
    costs = []
    for i in range(8):
        await_fit(folder / f"lane{i}.log", i, timeout=16000)
        for name in NAMES:
            _, doc = fit_record(root, name, i, order)
            costs.append(ho.costs(doc["stats"], "reader", "shared", i, 0., doc["file"]))
            for tick in CLOCKS:
                home = folder / tick / str(i)
                q = ar.get(home / (name + ".json"))
                assert (q["model"], q["split"], q["order"]) == (doc["file"], split, lock)
                assert (q["slot"], q["tick"], q["name"], q["input"]) == (i, tick, name, inputs)
                for p in PANELS:
                    f = home / f"{p}_{name}.npy"
                    v = np.load(f, mmap_mode="r", allow_pickle=False)
                    assert v.shape == hf.shape(p, DESIGN) and v.dtype == np.float32 and np.isfinite(v).all()
                    key = f.relative_to(folder).as_posix()
                    assert key not in files and ar.stamp(f) == q["outputs"][p]
                    files[key] = q["outputs"][p]
        print("validated", i, len(files), flush=True)
    assert len(files) == 16*len(NAMES)*len(PANELS)
    rows(folder / "budget.csv", costs)
    ar.put(folder / "supplement.json", dict(split=split, lock=lock, files=files,
           costs=ar.stamp(folder / "budget.csv"), readers=NAMES))
    print("sealed", ar.stamp(folder / "supplement.json"), flush=True)


def added(root, p, tick, docs, manifest, target):
    _, order, meta = docs
    folder = root / "matrix55a"
    ans = ar.load(root / "answer55a" / (p + ".npz"), meta["panels"][p]["answer"])
    y = torch.tensor(ans["y"], device="cuda", dtype=torch.float64)
    np.testing.assert_allclose(hr.raw(y).cpu().numpy(), target, rtol=1.e-12, atol=1.e-14)
    j = torch.arange(3, device="cuda")[:, None, None]
    k = torch.arange(len(y), device="cuda")[None, :, None]
    all_slots = []
    for i in range(8):
        key = order["runs"][i]["stage"][tick]["files"][p]
        z = ar.load(root / "orders55a" / tick / str(i) / (p + ".npz"), key)
        idx = np.take(z["choice"], [DESIGN.choices.index(s) for s in PICKS], axis=2)
        assert (idx[:, :, 1] == 0).all()
        idx = torch.tensor(idx, dtype=torch.long, device="cuda")
        losses = []
        for name in NAMES:
            file = f"{tick}/{i}/{p}_{name}.npy"
            assert ar.stamp(folder / file) == manifest["files"][file]
            a = np.load(folder / file, allow_pickle=False)
            q = torch.as_tensor(a, device="cuda", dtype=torch.float64)
            losses.append(hr.raw(q[j, k, idx] - y[None, :, None]))
        all_slots.append(torch.stack(losses, 3).cpu().numpy())
    return np.stack(all_slots)


def run(root, slot, split, lock, primary, secondary):
    configure()
    assert slot in range(8) and torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name()
    docs = hr.require(root / "fore55a", root / "orders55a", root / "split55a",
                      primary, lock, split, DESIGN)
    f = root / "matrix55a" / "supplement.json"
    assert ar.stamp(f) == secondary
    manifest = ar.get(f)
    assert (manifest["split"], manifest["lock"]) == (split, lock)
    tick, tag = CLOCKS[slot//4], hs.SETS[slot%4]
    gaps = [GAPS.index(int(tag[3:]))] if tag != "all" else list(range(3))
    plan = hs.design(hs.DRAWS, PRNG, count=8, sizes=dict(zip(PANELS, UNITS)))
    out = root / "extended55a" / str(slot)
    base = root / "risk55a" / str(slot)
    ledger = ar.get(base / "ledger.json")
    assert ledger["seal"] == primary and ledger["tag"] == tag and ledger["clock"] == tick
    ref = table(base, "scores", ledger["scores"])
    baseline = {(q["view"], q["panel"], q["method"]): [float(q["spatial"]), float(q["full"])]
                for q in ref if q["view"] != "decision"}
    views = hs.VIEWS[1:]
    data = {key: [] for key in views}
    for p in PANELS:
        x, proof = hs.load(root / "reduce55a", p, tick, primary, POLICIES)
        assert ledger["slots"][p] == proof
        more = added(root, p, tick, docs, manifest, x["target"])
        x["reader"] = np.concatenate((x["reader"], more), axis=4)
        for key in views:
            data[key].append(hs.risk(plan, p, hs.collapse(x, x["unit"], key), gaps, "cuda"))
        print(tick, tag, p, flush=True)
        del x
    scores, contrasts = [], []
    for key, curves in data.items():
        risk = np.stack(curves)
        common = dict(tick=tick, subset=tag, view=key)
        for q in hs.scores(risk, key, compare, PANELS, FAMILIES, CONTRAST):
            if q["method"] in DESIGN.readers:
                np.testing.assert_allclose([q["spatial"], q["full"]], baseline[key, q["panel"], q["method"]],
                                           rtol=1.e-11, atol=1.e-12)
            scores.append(dict(**common, **q))
        for q in hs.summary(risk, key, compare, PANELS, FAMILIES, CONTRAST):
            contrasts.append(dict(**common, **q))
    rows(out / "scores.csv", scores)
    rows(out / "comparisons.csv", contrasts)
    ar.put(out / "ledger.json", dict(clock=tick, tag=tag, primary=primary, secondary=secondary,
           draws=hs.DRAWS, seed=PRNG, scores=ar.stamp(out / "scores.csv"),
           comparisons=ar.stamp(out / "comparisons.csv")))
    print("end", slot, flush=True)


if __name__ == "__main__":
    op, which, directory, split, lock, *extra = sys.argv[1:]
    root = Path(directory)
    assert ar.stamp(root / "split55a" / "manifest.json") == split
    assert ar.stamp(root / "orders55a" / "locked.json") == lock
    if op == "forecast":
        forecast(root, int(which), split, lock)
    elif op == "seal":
        seal(root, split, lock)
    elif op == "score":
        run(root, int(which), split, lock, *extra)
    else:
        raise ValueError(op)
