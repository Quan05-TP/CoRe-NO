"""Sensitivity to resampling Rayleigh-Prandtl combinations, preserving trajectories."""
import argparse
from pathlib import Path
import re

import numpy as np

from . import audit, review
from unified import stats


def blocked(root, draws=10000):
    root = Path(root)
    tasks, arms, seeds, scores, _, pins = review._load(root,"Resolve")
    task = "RBv" if "RBv" in tasks else "RB"
    groups = scores[task, arms[0], seeds[0]]["groups"]
    def physical(g):
        m = re.fullmatch(r"RB-test-rayleigh_benard_Rayleigh_(.+)_Prandtl_(.+)-[0-9]+",g)
        if not m:
            raise ValueError("unknown trajectory "+g)
        return m.group(1)+" / "+m.group(2)
    pairs = [physical(g) for g in groups]
    names = sorted(set(pairs))
    matrix = np.array([[name == pair for pair in pairs] for name in names], dtype=bool)
    if len(names)!=35 or not (matrix.sum(0)==1).all():
        raise ValueError("require 35 distinct parameter combinations")
    raw = np.array([[scores[task,a,s]["errors"] for s in seeds] for a in arms],dtype=float)
    errors = (raw @ matrix.T / matrix.sum(1)).transpose(2,1,0)
    n = len(names)
    rng = np.random.default_rng(stats.BOOT)
    weights = rng.multinomial(n,np.full(n,1./n),size=draws)/n
    by_group = errors.mean(1)
    reps = weights @ by_group
    avg = by_group.mean(0)
    group_rows = []
    result = []
    for label, controls in (("external",review.EXTERNAL),
                            ("expanded",review.EXTERNAL+("Adaptive",)),
                            ("all_controls",arms[1:])):
        eligible = [arms.index(a) for a in controls]
        winner = eligible[avg[eligible].argmin()]
        ratio = avg[0]/avg[winner]
        lo,hi = stats._limits(reps[:,0]/reps[:,eligible].min(1))
        result.append(dict(task=task, comparison=label, control=arms[winner],
                           ratio=ratio, lo95=lo, hi95=hi, groups=n,
                           win_vs_fixed=int(np.sum(by_group[:,0]<by_group[:,winner])),
                           win_vs_reselected=int(np.sum(by_group[:,0]<by_group[:,eligible].min(1)))))
    for i,name in enumerate(names):
        group_rows.append(dict(condition=name, count=int(matrix[i].sum()),**dict(zip(arms,by_group[i]))))
    out = root/"parameters"
    out.mkdir()
    review._csv(out/"conditions.csv",group_rows)
    review._csv(out/"ratios.csv",result)
    audit._json(out/"audit.json",dict(**pins,seed=stats.BOOT,draws=draws,
                                     code=audit._sha(Path(__file__).read_bytes())))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(blocked(**vars(p.parse_args())))
