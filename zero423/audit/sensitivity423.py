"""Additional sensitivity checks, kept distinct from the frozen report.

The three primary task contrasts use a two-sided, centered paired bootstrap of
the difference in mean group MSE and Holm's step-down correction. Assumes the
reported groups are independent. Does not reselect baselines or resample fits.
"""
import argparse
from pathlib import Path
import numpy as np
import audit_result423 as audit


def holm(ps):
    p = np.asarray(ps, dtype=float)
    if p.ndim != 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("invalid probabilities")
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return result


def paired_p(delta, rng, repetitions=50000):
    if len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("need two or more finite paired groups")
    observed = delta.mean()
    centered = delta-observed
    hits = 0
    for k in range(0, repetitions, 100):
        n = min(repetitions-k, 100)
        indices = rng.integers(len(delta), size=(n, len(delta)))
        hits += np.count_nonzero(np.abs(centered[indices].mean(axis=1)) >= abs(observed))
    return (1+hits)/(1+repetitions)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file',type=Path)
    ap.add_argument('--sha256', required=True)
    a = ap.parse_args()
    digest, docs, data = audit.archive(a.file, a.sha256)
    ids = audit.protocol(docs,data)
    pool = audit.collect(docs,data,ids)
    summary = docs['summary']
    audit.summarize(pool,summary,False)
    rng = np.random.default_rng(20261214)
    p = []
    per_seed = []
    print('SUPPLEMENTAL  |  fixed fits, fixed reference, anonymous groups')
    for key in audit.PRIMARY:
        ref = summary['contrasts'][key]['reference']
        model,base = [np.stack([pool[key][method][s][1] for s in audit.SEEDS])
                      for method in ('P',ref)]
        p.append(paired_p((model-base).mean(axis=0),rng))
        per_seed.append(np.sqrt(model.mean(1)/np.maximum(1.e-20,base.mean(1))))
        # Average group-level RMSE instead of taking a root after pooling.
        ratio = np.sqrt(model).mean()/max(1.e-20,np.sqrt(base).mean())
        print(key, 'change using mean of group RMSE (% reduction)',round(100*(1-ratio),3))
    print('Paired mean MSE null, two-sided centered bootstrap, 50000 resamples.')
    for key,raw,adjusted in zip(audit.PRIMARY,p,holm(p)):
        print(key,'p=%.6g Holm(3)=%.6g'%(raw,adjusted))
    print('Three-task reductions separately by seed (13/29/47), %',
          np.round(100*(1-np.prod(per_seed,axis=0)**(1/3)),3).tolist())
    print('No adjustment for model selection or geometry-family dependence.')
    print('ZIP',digest)


if __name__=='__main__':
    main()
