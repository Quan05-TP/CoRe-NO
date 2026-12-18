"""NOAA PSL monthly fields with a common chronological holdout.

python -B -m ident.earth --out DATA_DIR

Each NPZ contains only field[month,latitude,longitude] in physical units
and group[month]. Values run north to south, west to east, without spatial
resampling. The 32 x 32 boxes are fixed geographically, never selected by
model error. AIR and MSLP belong to one atmospheric reanalysis family.
SST is an observation-based gridded reconstruction, not raw station data.
A center gap is an artificial withholding of analyzed grid cells. Upstream
assimilation and spatial smoothing can already couple center and exterior.

Months are correlated. Use aligned year blocks (and multi-year sensitivity
checks), not an independent-object bootstrap across months. Each adjacent
pair of splits is separated by two entirely unused calendar years. This
module validates availability and encodes held-out fields, never estimates
statistics or learns normalizations from them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import requests


BASE = "https://psl.noaa.gov/thredds/fileServer/Datasets/"
ATM = "ncep.reanalysis.derived/surface/"
SEA = "noaa.ersst.v5/"
TASKS = ("AIR", "MSLP", "SST")
SOURCES = {"AIR": (ATM+"air.mon.mean.nc", "air", "degC"),
           "MSLP": (ATM+"mslp.mon.mean.nc", "mslp", "Pascals"),
           "SST": (SEA+"sst.mnmean.nc", "sst", "degC")}
YEARS = {"train": (1979, 2002), "val": (2005, 2012), "test": (2015, 2024)}
ATMO_INFO = "https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html"
SEA_INFO = "https://www.ncei.noaa.gov/products/extended-reconstructed-sst"


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(out, name):
    folder = out/"raw_earth"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/Path(name).name
    if not path.is_file():
        tmp = path.with_suffix(".nc.part")
        for attempt in range(4):
            try:
                with requests.get(BASE+name, stream=True, timeout=(20, 90)) as response:
                    if response.status_code != 200:
                        raise OSError(f"HTTP {response.status_code} for {name}")
                    with tmp.open("wb") as f:
                        for block in response.iter_content(1 << 18):
                            f.write(block)
                    size = int(response.headers.get("Content-Length", tmp.stat().st_size))
                    if tmp.stat().st_size != size or not h5py.is_hdf5(tmp):
                        raise OSError("partial HDF5 download")
                os.replace(tmp, path)
                break
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    if not h5py.is_hdf5(path):
        raise ValueError(f"invalid NetCDF4/HDF5 source {path}")
    return path


def _text(value):
    return value.decode("ascii") if isinstance(value, bytes) else str(value)


def _months(timevar):
    units = _text(timevar.attrs["units"])
    kind, origin = units.split(" since ", 1)
    if kind not in ("hours", "days") or origin.split()[0] not in ("1800-1-1", "1800-01-01"):
        raise ValueError("unsupported time coordinates")
    start = dt.datetime(1800, 1, 1)
    dates = [start+dt.timedelta(**{kind: float(t)}) for t in timevar[:]]
    return [d.strftime("%Y-%m") for d in dates]


def _axis(var, start, step):
    desired = start+step*np.arange(32)
    coords = var[:]
    i = int(np.argmin(abs(coords-start)))
    if not np.array_equal(coords[i:i+32], desired):
        raise ValueError("native grid changed")
    return slice(i, i+32), desired.tolist()


def _read(data, indices):
    raw = data[indices]
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite values in fixed region")
    for attr in ("_FillValue", "missing_value"):
        if attr in data.attrs and np.isin(raw, data.attrs[attr]).any():
            raise ValueError("missing data in fixed region, refusing imputation")
    def scalar(name, fallback):
        return float(np.asarray(data.attrs.get(name, fallback)).item())
    values = raw.astype(float)*scalar("scale_factor", 1.)+scalar("add_offset", 0.)
    if not np.isfinite(values).all() or np.any(abs(values) > 1.e10):
        raise ValueError("bad physical values or unrecognized missing sentinel")
    return values.astype("f4")


def compile_task(out, task):
    out = Path(out)
    source, key, units = SOURCES[task]
    path = _fetch(out, source)
    sea = task == "SST"
    meta = dict(task=task, family="NOAA ERSST v5" if sea else "NCEP/NCAR Reanalysis 1",
                provider="NOAA Physical Sciences Laboratory, Boulder, Colorado, USA",
                source_info=SEA_INFO if sea else ATMO_INFO, url=BASE+source,
                raw_sha256=_sha(path), raw_bytes=path.stat().st_size, variable=key,
                units=units, order="monthly chronological, north to south, increasing east longitude",
                block="calendar year, 12 consecutive months, aligned across tasks",
                buffer_months=24, split_protocol="custom chronological air/ocean reconstruction",
                interpolation="none, native grid points", splits={})
    with h5py.File(path, "r") as file:
        data = file[key]
        months = _months(file["time"])
        if (_text(data.attrs["units"]) != units or len(set(months)) != len(months)
                or data.shape != (len(months), len(file["lat"]), len(file["lon"]))):
            raise ValueError("unexpected units, time axis or grid dimensions")
        # Both atmosphere variables use the same North Pacific window.
        lat, meta["lat"] = _axis(file["lat"], 14. if sea else 60., -2. if sea else -2.5)
        lon, meta["lon"] = _axis(file["lon"], 192. if sea else 135., 2. if sea else 2.5)
        for part, (first, last) in YEARS.items():
            expected = [f"{y:04d}-{m:02d}" for y in range(first, last+1) for m in range(1, 13)]
            start = months.index(expected[0])
            end = start+len(expected)
            if months[start:end] != expected:
                raise ValueError("monthly time axis incomplete")
            values = _read(data, (slice(start, end), lat, lon))
            group = np.array([task+"-"+month for month in expected], dtype=str)
            target = out/f"{task}.{part}.npz"
            tmp = target.with_suffix(".npz.part")
            with tmp.open("wb") as f:
                np.savez(f, field=values, group=group)
            os.replace(tmp, target)
            meta["splits"][part] = dict(count=len(group), shape=list(values.shape),
                                        first=expected[0], last=expected[-1], sha256=_sha(target))
            print(task, part, len(group), flush=True)
    report = out/f"{task}.source.json"
    tmp = report.with_suffix(".json.part")
    tmp.write_text(json.dumps(meta, sort_keys=True, indent=2)+"\n", encoding="utf8")
    os.replace(tmp, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    for task in args.tasks:
        compile_task(args.out, task)


if __name__ == "__main__":
    main()
