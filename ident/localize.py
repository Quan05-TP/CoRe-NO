"""Post-score localization of excess squared error. This module never trains."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import audit, panels, response, review


def localize(base, panel):
    base = Path(base)
    root = base/panel
    tasks, arms, seeds, scores, _, pins = review._load(root,"Resolve")
    targets = base/("cross" if panel.startswith("probe_") else "idData")/"labels"
    stamp = json.loads((root/"seal.json").read_bytes())
    receipt = json.loads((root/"scored.json").read_bytes())
    u,band = [a.numpy() for a in response.basis("cpu")]
    idx = np.arange(10)
    edge = np.minimum(idx,9-idx)
    rings = np.minimum.outer(edge,edge).ravel()
    regions = [("depth", "outer", rings<2), ("depth","core",rings>=2)]
    regions.extend(("frequency",str(i),band==i) for i in range(5))
    rows = []
    for task in tasks:
        f = targets/(task+".npz")
        audit._check(panels.digest(f)==receipt["labels"][task]["sha256"], "changed labels")
        z = panels.read(f)
        truth = z["y"].astype(float)
        def mean(arm):
            return np.mean([scores[task,arm,s]["errors"] for s in seeds])
        competitors = review.EXTERNAL+("Adaptive",)
        best = min(competitors,key=mean)
        for arm in dict.fromkeys(("Resolve",best,"Uniform","Single","NoSpace","Mean")):
            sums = np.zeros(len(regions))
            total = 0.
            for seed in seeds:
                name = f"{task}.{arm}.{seed}.npz"
                p = root/"forecast"/name
                audit._check(panels.digest(p)==stamp["forecasts"][name],"changed predictions")
                residual = panels.read(p)["pred"]-truth
                expected = scores[task,arm,seed]["errors"]
                err = np.sqrt((residual**2).mean(1)).reshape(len(expected),-1).mean(1)
                audit._check(np.allclose(err,expected,rtol=1.e-12,atol=0.),"inconsistent errors")
                total += np.mean(residual**2)/len(seeds)
                spectral = residual@u
                for i,(kind, zone, mask) in enumerate(regions):
                    x = residual if kind=="depth" else spectral
                    sums[i] += np.mean(x[:,mask]**2)/len(seeds)
            for kind in ("depth","frequency"):
                energy = sum(s*mask.mean() for s,(k,zone,mask) in zip(sums,regions) if k==kind)
                audit._check(np.isclose(total,energy,rtol=1.e-8,atol=0.),"energy mismatch")
            for s,(kind,zone,mask) in zip(sums,regions):
                rows.append(dict(panel=panel, task=task, arm=arm, control=best, metric=kind,
                                 region=zone, sites=int(mask.sum()), pooled_rmse=float(np.sqrt(s)),
                                 share=float(mask.mean()*s/total), full_rmse=float(np.sqrt(total))))
    review._csv(root/"localization.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("panel")
    localize(**vars(p.parse_args()))
