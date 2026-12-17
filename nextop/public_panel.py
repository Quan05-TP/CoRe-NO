"""External-only re-evaluation of the existing six Atlas public test splits.

public() reads only group, x, q and w. Its zeros in y are shape placeholders
for data._packed. Strip the packed y via runner.visible before inference.
labeled() uses the same deterministic selection and may be called by the
scorer once all predictions have been committed. Pass both calls the union
of training and validation group IDs for this task via exclude.

This is a retrospective adapted metric. AR, EL and PO use a fixed realization
of area-proportional systematic sampling. Over the random phase the weighted
mean of a node function is unbiased for the source quadrature. This does not
make the square root of a sampled mean squared error unbiased.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from . import data


TASKS = ('AR','CY','LDC','HX','EL','PO')
COUNTS = dict(AR=496,CY=100,LDC=988,HX=310,EL=256,PO=256)
CHANNELS = dict(AR=4,CY=2,LDC=3,HX=4,EL=2,PO=1)
AREA = ('AR','EL','PO')
POINTS = 256


def _quantiles(w, task, filename):
    # A different phase per object avoids repeatedly hitting the same nodes
    # of the fixed EL/PO meshes. No model seed, field value or covariate enters.
    salt = f'{data.DATA_SEED}|{task}|test|{filename}|systematic-area-v1'
    phase = (int(data._hash(salt)[:13],16)+.5)*2.**-52
    cdf = np.cumsum(w,dtype=np.float64)
    cdf /= cdf[-1]
    u = np.minimum((np.arange(POINTS)+phase)/POINTS,np.nextafter(1.,0.))
    # Repeated nodes represent repeated mass. Dropping or reweighting them
    # by the original areas a second time would change the integration rule.
    return np.searchsorted(cdf,u,side='right')


def _row(f, task, filename, group, labels):
    x = data._drivers(f['x'])
    if len(x)>data.CAP:
        x = x[data._indices(x)]
    q = np.asarray(f['q'],dtype='f4')
    w = np.asarray(f['w'],dtype='f4')
    data._check(q.ndim==2 and q.shape[1]==2 and len(q)>0 and np.isfinite(q).all(),
                'invalid query geometry')
    data._check(w.shape==(len(q),) and np.isfinite(w).all() and
                np.all(w>=0) and np.isfinite(w.sum()) and w.sum()>0,
                'invalid quadrature')
    if task in data.CENTERS:
        data._check(len(q)==data.CENTERS[task][1] and data._center(q).all() and
                    np.all(w==w[0]), 'unexpected center panel '+task)
    original = len(q)
    take = slice(None)
    if task in AREA:
        take = _quantiles(w,task,filename)
        q = q[take]
        w = np.full(POINTS,1./POINTS,dtype='f4')
    channels = CHANNELS[task]
    if labels:
        full = np.asarray(f['y'],dtype='f4')
        data._check(full.shape==(original,channels) and np.isfinite(full).all(),
                    'invalid public field '+filename)
        y = full[take]
    else:
        y = np.zeros((len(q),channels),dtype='f4')
    return dict(x=x,q=q,w=w,y=y,group=group,
                sx=np.empty((0,2),'f4'),sy=np.empty((0,1),'f4'))


def _load(root, task, exclude, *, labels):
    data._check(task in TASKS,'unsupported public system')
    base = Path(root)/task
    path = base/'test'
    data._check(not base.is_symlink() and not path.is_symlink() and path.is_dir(),
                'missing or linked public split')
    prefix = f'{data.DATA_SEED}|{task}|test|'
    paths = sorted(path.glob('*.npz'),key=lambda p:data._hash(prefix+p.name))
    n = COUNTS[task]
    windows = 16 if task=='CY' else 1
    data._check(len(paths)==n*windows, 'incomplete public split '+task)
    blocked = {data._group(g) for g in exclude}
    counts = Counter()
    rows = []
    for p in paths:
        data._check(not p.is_symlink() and p.is_file(),'missing or linked public object')
        with np.load(p,allow_pickle=False) as f:
            group = data._group(f['group'])
            data._check(group not in blocked,'train/validation group in public evaluation '+task)
            counts[group] += 1
            if counts[group]==1:
                rows.append(_row(f,task,p.name,group,labels))
    data._check(len(rows)==n and all(k==windows for k in counts.values()),
                'wrong group count or window multiplicity '+task)
    return rows


def public(root, task, exclude=()):
    """One external-input row per group, with zero-filled shape stubs."""
    return _load(root,task,exclude,labels=False)


def labeled(root, task, exclude=()):
    """Scorer-only view, ordered and sampled exactly as public()."""
    return _load(root,task,exclude,labels=True)
