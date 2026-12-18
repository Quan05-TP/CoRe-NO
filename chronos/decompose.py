"""Post-score attribution of the 10x10 squared physical error."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import audit, report


def _stats(p,y):
    truth = y-y.mean(-1,keepdims=True)
    shape = p-p.mean(-1,keepdims=True)
    bias = (p-y).mean(-1)
    total = np.mean((p-y)**2)
    offset = np.mean(bias**2)
    detail = np.mean((shape-truth)**2)
    assert np.isclose(total,offset+detail)
    zero = np.mean(truth**2)
    corr = (np.mean(truth*shape)/np.sqrt(zero*np.mean(shape**2))
            if np.std(shape)>1.e-11 else None)
    return dict(mse=total,mean_mse=offset,shape_mse=detail,
                no_shape_mse=zero,shape_skill=1-detail/zero,shape_corr=corr,
                shape_amplitude=np.sqrt(np.mean(shape**2)/zero),
                mean_error_fraction=offset/total)


def decompose(raw,root):
    values, groups, arms, seeds, pins = report._read(root)
    info = json.loads((root/"seal.json").read_bytes())
    rows = []
    for task in sorted(groups):
        path = raw/f"{task}.test.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=info["sources"][path.name]:
            raise ValueError("changed labels")
        with np.load(path,allow_pickle=False) as data:
            y = data["y"].astype(float)
            assert tuple(data["group"])==groups[task]
        for arm in arms:
            preds,elapsed = [],[]
            for seed in seeds:
                key = f"{task}.{arm}.{seed}"
                path = root/"pred"/(key+".npz")
                if hashlib.sha256(path.read_bytes()).hexdigest()!=info["predictions"][path.name]:
                    raise ValueError("changed forecast")
                with np.load(path,allow_pickle=False) as packet:
                    preds.append(packet["pred"].astype(float))
                rec = json.loads((root/"timing"/(key+".json")).read_bytes())
                elapsed.append(rec["seconds"]+rec.get("inference",0.))
            rows.append(dict(task=task,arm=arm,seconds=float(np.mean(elapsed)),
                             rmse=float(values[task,"errors"][arms.index(arm)].mean()),
                             **_stats(np.stack(preds),y)))
    report._csv(root/"report"/"decomposition.csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("root",type=Path)
    a = p.parse_args()
    for layout in ("one","three","small"):
        decompose(a.raw,a.root/layout)
