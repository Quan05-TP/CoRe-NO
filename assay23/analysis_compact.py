"""Reduce diagnostic volume without mixing seeds, panels or treatments.

Use only secondary metric tables. Never replace official statistics,
timings, risk arrays or pre-specified inference with this digest.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


# Every nonmetric key must be declared explicitly. A change in a metric
# name or in uniqueness fails closed. The script does not select readers.
SPECS = {
    "factors": ("kind", "near", "far", "mode"),
    "signed": ("kind", "depth"),
    "moments": ("measure",),
    "direction": (),
    "prob": (),
    "decision": ("action",),
    "offset": ("design",),
    "phase": ("design", "scope", "near", "far"),
    "scale": ("design", "feature", "period"),
    "event": ("design", "head", "comparison"),
    "release": ("design", "head", "comparison", "rule"),
    "action": ("design",),
}
# The modulus of a mean complex coefficient is not the average coherence.
# Keep the signed real and imaginary coordinates and exclude angular means.
OMIT = ("angle",)


def group(path, stem, seeds):
    keys = ("arm", "panel", *SPECS[stem])
    with path.open(encoding="utf8", newline="") as f:
        stream = csv.DictReader(f)
        fields = tuple(stream.fieldnames)
        if not set((*keys, "seed")) <= set(fields):
            raise ValueError(("keys", stem, fields))
        metrics = [k for k in fields if k not in keys+("seed",)+OMIT]
        info = defaultdict(dict)
        for row in stream:
            signature = tuple(row[k] for k in keys)
            seed = int(row["seed"])
            if seed not in seeds or seed in info[signature] or None in row:
                raise ValueError(("extra row", signature, seed))
            values = [float(row[k]) if row[k] else None for k in metrics]
            if any(v is not None and not math.isfinite(v) for v in values):
                raise ValueError(("nonfinite", signature))
            info[signature][seed] = values
    if not info:
        raise ValueError(("empty", stem))
    return keys, metrics, info


def digest(path, stem, seeds):
    from .analysis_report import ANALYTIC
    keys, metrics, info = group(path, stem, seeds)
    for label, cell in sorted(info.items()):
        allowed = seeds[:1] if stem == "direction" and label[0] in ANALYTIC else seeds
        if set(cell) != set(allowed):
            raise ValueError(("seed", stem, label, sorted(cell)))
        result = dict(zip(keys, label, strict=True))
        result["seeds"] = len(cell)
        missing = []
        for j, k in enumerate(metrics):
            z = [cell[i][j] for i in allowed]
            # A mean defined on fewer than all seeds can favor failures.
            if any(v is None for v in z):
                missing.append(k + "=" + str(len(z) - z.count(None)))
                result[k] = ""
            else:
                result[k] = format(math.fsum(z)/len(z), ".10g")
        result["available_if_incomplete"] = "|".join(missing)
        yield result


def checksum(f):
    h = hashlib.sha256()
    with f.open("rb") as fp:
        for block in iter(lambda: fp.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def export(src, target, names):
    design = json.loads((src/"design.json").read_bytes())
    seeds = design["seeds"]
    if len(seeds) != len(set(seeds)):
        raise ValueError("seed list")
    target.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in names:
        path = src / (name+".csv")
        out = target / (name+".csv")
        original = checksum(path)
        count = 0
        with out.open("x", newline="", encoding="utf8") as f:
            for row in digest(path, name, seeds):
                if not count:
                    w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    w.writeheader()
                w.writerow(row)
                count += 1
        if checksum(path) != original:
            raise ValueError("source changed")
        report[name] = {"rows": count, "source": original, "mean": checksum(out)}
        print(name, count, flush=True)
    with (target/"diagnostic_hashes.json").open("x", encoding="utf8", newline="") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("names", nargs="+", choices=SPECS)
    opts = p.parse_args()
    export(opts.src, opts.dest, opts.names)
