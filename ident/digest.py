"""Compact tables from verified receipts for reproduction and reporting."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from . import audit

PANEL = tuple(f"{k}_{d}" for k in ("within","transfer","probe") for d in ("sparse","dense"))


def _read(root, table):
    with (root/table).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def _write(out, key, rows):
    with (out/(key+".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compact(base, out):
    base, out = Path(base), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    contrast, cost, effects, parameters, coverage = [],[],[],[],[]
    sums = {}
    for panel in PANEL:
        root = base/panel
        seal = json.loads((root/"frozen.json").read_bytes())
        for path, key in (("fits.json","costs"),("seal.json","seal")):
            audit._check(audit._sha((root/path).read_bytes())==seal[key],"broken "+path)
        verified = json.loads((root/"stress/audit.json").read_bytes())
        audit._check(verified["seal"] == seal["seal"] and
                     verified["scored"] == audit._sha((root/"scored.json").read_bytes()) and
                     verified["results"] == audit._sha((root/"stress/ratios.csv").read_bytes()),
                     "inconsistent result digest")
        sums[panel] = dict(seal, frozen=audit._sha((root/"frozen.json").read_bytes()))
        for r in _read(root,"stress/ratios.csv"):
            contrast.append(dict(panel=panel,**r))
        for r in _read(root,"parameters/ratios.csv"):
            parameters.append(dict(panel=panel,**r))
        fits = json.loads((root/"fits.json").read_bytes())
        table = _read(root,"report/abs/costs.csv")
        for arm in sorted(set(r["arm"] for r in table)):
            seconds = [r["seconds"] for r in fits.values() if r["arm"]==arm]
            inf = [float(r["inference"]) for r in table if r["arm"]==arm]
            cost.append(dict(panel=panel, arm=arm, fits=len(seconds), median_s=median(seconds),
                             max_s=max(seconds), total_s=sum(seconds),
                             mean_test_panel_inference_s=mean(inf)))
        effects.extend(dict(panel=panel, **r) for r in _read(root,"report/abs/contrasts.csv"))
        if panel.startswith("within_"):
            calibrated = _read(root,"calibration/summary.csv")
            selective = _read(root,"calibration/selective.csv")
            for task in sorted(set(r["task"] for r in calibrated)):
                rows = [r for r in calibrated if r["task"]==task and r["method"]=="local"
                        and r["finite"]=="True"]
                fixed = [r for r in calibrated if r["task"]==task and r["method"]=="constant"
                         and r["finite"]=="True"]
                curves = [r for r in selective if r["task"]==task and r["target_pct"]=="80"]
                avg = lambda rr,key:mean(float(r[key]) for r in rr)
                coverage.append(dict(panel=panel, task=task, rule=rows[0]["rule"],
                    unit=rows[0]["unit_type"], units=rows[0]["evaluation_units"],
                    coverage=avg(rows,"coverage"), constant_coverage=avg(fixed,"coverage"),
                    width_ratio=avg(rows,"mean_width")/avg(fixed,"mean_width"),
                    spearman=avg(rows,"spearman"),
                    risk_ratio80=avg(curves,"rmse")/avg(curves,"random_rmse")))
    _write(out,"comparisons",contrast)
    _write(out,"time",cost)
    _write(out,"fixed",effects)
    _write(out,"parameters",parameters)
    _write(out,"uncertainty",coverage)
    (out/"commitments.json").write_bytes(audit._encode(sums))
    return contrast


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("out")
    compact(**vars(p.parse_args()))
