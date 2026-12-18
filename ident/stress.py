"""Challenge the fixed primary method with stronger retrospective minima.

The original ten-model comparison is preserved. Supplementary comparisons add
the previous adaptive kernel, then the same-library controls. All minima are
reselected within a task, separately for each bootstrap draw and each seed.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import audit, review, families
from unified import stats


def challenge(records, tasks, arms, seeds, controls, mode, name, draws):
    idx = [arms.index(a) for a in controls]
    rng = np.random.default_rng(stats.BOOT)
    weights = rng.multinomial(len(seeds), np.full(len(seeds),1/len(seeds)), size=draws)/len(seeds)
    parts, winners, errors = {}, {}, {}
    fixed = np.ones((draws, 1))
    for t in tasks:
        v = np.array([[records[t,a,s]["errors"] for s in seeds] for a in arms])
        by_seed = v.mean(2).T
        avg = by_seed.mean(0)
        winner = idx[avg[idx].argmin()]
        winners[t] = arms[winner]
        errors[t] = avg[0],avg[winner]
        pooled = v.mean(1,keepdims=True)
        main = review._draw(t,pooled,fixed)
        block = main
        if mode=="abs" and t in audit.EARTH:
            block = review._draw(t,pooled.reshape(len(arms),1,-1,2).mean(-1),fixed)
        panel = dict(point=avg,seed=by_seed,main=main,block=block,
                     crossed=review._draw(t,v,weights))
        parts[t] = {k:families._relative(z,idx)[...,0] for k,z in panel.items()}
    if set(tasks)==set(families.TASKS):
        groups = families.FAMILIES
    else:
        groups = {t:(t,) for t in tasks}
    fam = {f:families._pool([parts[t] for t in group]) for f,group in groups.items()}
    out = []
    for level, group in (("task",parts),("family",fam),("macro",{"all":families._pool(list(fam.values()))})):
        for t, vals in group.items():
            intervals = {key:stats._limits(vals[key]) for key in ("main","block","crossed")}
            win = int(np.sum(vals["seed"] < 1.))
            stable = win==len(seeds) and max(hi for lo,hi in intervals.values()) < 1.
            primary,other = errors[t] if level=="task" else (None,None)
            row = dict(mode=mode, comparison=name, level=level, task=t,
                       control=winners[t] if level=="task" else None,
                       error=primary, control_error=other, ratio=vals["point"],
                       gain_pct=100.*(1.-vals["point"]), seed_wins=win, stable=stable)
            for key,(lo,hi) in intervals.items():
                row[key+"_lo95"],row[key+"_hi95"] = lo,hi
            out.append(row)
    return out


def report(root, draws=10000):
    root = Path(root)
    tasks, arms, seeds, scores, deltas, pins = review._load(root, "Resolve")
    groups = dict(external=review.EXTERNAL, expanded=review.EXTERNAL+("Adaptive",),
                  all_controls=arms[1:], adaptive_only=("Adaptive",),
                  same_bank=("Single","Uniform","NoScreen"))
    rows = []
    for mode, rec in (("abs",scores),("delta",deltas)):
        for name, controls in groups.items():
            rows.extend(challenge(rec,tasks,arms,seeds,controls,mode,name,draws))
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/"stress"
        stage.mkdir()
        review._csv(stage/"ratios.csv", rows)
        audit._json(stage/"audit.json", dict(**pins,draws=draws,seed=stats.BOOT,groups=groups,
                    results=audit._sha((stage/"ratios.csv").read_bytes()),
                    code=audit._sha(Path(__file__).read_bytes())))
        stage.rename(root/"stress")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(len(report(**vars(p.parse_args()))))
