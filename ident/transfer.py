"""Leave-one-physical-family-out transfer on fixed exterior sensor layouts.

source(cache, layout, held) reads only source training archives. De-normalize
their observed readings and labels using those archives' own training moments,
then express each response relative to that object's exterior. The source
output has no task or group column. Fit one shared model on these arrays.

For a held-out query pass raw x from pure/<layout>/<task>.test.npz to views.
Never use the target training moments or the already normalized test inputs.
Restore a prediction with location + scale * pred, using [N,1] statistics.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

import numpy as np

from . import panels


FOLDS = {'climate':tuple(panels.CLIMATE),
         **{t:(t,) for t in panels.TASKS if t not in panels.CLIMATE}}
MAX_PER_SOURCE = 256
_YEARS = range(1979,2003)
_MONTHS = tuple(f'{y}-{m:02d}' for y in _YEARS for m in range(1,13))


def calendar_order(per=MAX_PER_SOURCE):
    """Shared source months, ordered by eight disjoint three-year blocks.

    Select 32 out of 36 months in each block by a fixed task-independent
    hash when per=256. The final eighth is entirely in 2000-2002.
    """
    if not 8 <= per <= MAX_PER_SOURCE or per%8:
        raise ValueError('expected eight equally sized climate blocks')
    def rank(month):
        return hashlib.sha256(('transfer-calendar-v1|'+month).encode()).digest()
    return tuple(month for i in range(0,len(_MONTHS),36)
                 for month in sorted(_MONTHS[i:i+36],key=rank)[:per//8])


def _ordering(task,groups):
    if task in panels.CLIMATE:
        names = groups.astype(str).tolist()
        if any(re.fullmatch(r'[^-]+-\d{4}-\d{2}',s) for s in names):
            lookup = {s:i for i,s in enumerate(names)}
            if set(lookup) != {task+'-'+month for month in _MONTHS}:
                raise ValueError('incomplete or mismatched climate training calendar')
            return [lookup[task+'-'+m] for m in calendar_order()],True
    # Non-calendar identifiers are also used by synthetic fixtures.
    return sorted(range(len(groups)),key=lambda i:hashlib.sha256(
        ('transfer-v1|'+str(groups[i])).encode()).digest())[:MAX_PER_SOURCE],False


def _family(held):
    if isinstance(held,str):
        if held.lower()=='climate':
            return FOLDS['climate']
        if held in panels.TASKS:
            return next(group for group in FOLDS.values() if held in group)
    elif isinstance(held,(tuple,list,set,frozenset)):
        names = tuple(held)
        if len(names)==1 and names[0] in panels.TASKS:
            return _family(names[0])
        for group in FOLDS.values():
            if len(names)==len(group) and set(names)==set(group):
                return group
    raise ValueError('expected a known task or one complete held-out family')


def views(x):
    """Normalize visible sites only, with no pooled or cross-query statistics.

    Population standard deviations and means are accumulated and returned in
    float64. A constant exterior has no scale information, so the deterministic
    fallback is one physical unit. Unobserved values are never copied.
    """
    a = np.asarray(x)
    if (a.ndim!=4 or a.shape[1:]!=(3,20,20) or not len(a)
            or a.dtype.kind!='f' or not np.isfinite(a[:,1:]).all()):
        raise ValueError('expected raw floating-point [N,3,20,20] data')
    mask = a[0,1].astype(bool)
    if (not mask.any() or mask[panels.CORE].any() or not (a[:,1]==mask).all()
            or not (a[:,2]==a[0,2]).all()):
        raise ValueError('expected fixed exterior-only mask and confidence')
    exterior = a[:,0,mask].astype(np.float64)
    if not np.isfinite(exterior).all():
        raise ValueError('nonfinite exterior observations')
    location = exterior.mean(1,keepdims=True)
    scale = exterior.std(1,keepdims=True)
    scale = np.where(np.ptp(exterior,axis=1,keepdims=True)>0,scale,1.)
    if not np.isfinite(location).all() or not np.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('invalid exterior normalization')
    xn = np.zeros(a.shape,dtype=np.float32)
    xn[:,1:] = a[:,1:]
    xn[:,0,mask] = (exterior-location)/scale
    return xn,location,scale


def _read(path,mask,task):
    if not path.is_file() or path.is_symlink():
        raise ValueError('missing or linked source archive '+str(path))
    with np.load(path,allow_pickle=False) as z:
        x,y,groups,mean,scale = (z[k] for k in ('x','y','group','mean','scale'))
    if (groups.shape!=(len(x),) or not len(x) or len(set(groups.tolist()))!=len(x)
            or groups.dtype.kind not in 'SU' or y.shape!=(len(x),100)
            or x.shape!=(len(x),3,20,20) or not (x[:,1]==mask).all()
            or mean.shape!=(20,20) or scale.ndim or not np.isfinite(scale) or scale<=0):
        raise ValueError('invalid source training archive '+str(path))
    ids,calendar = _ordering(task,groups)
    raw = np.zeros((len(ids),3,20,20),np.float64)
    raw[:,1:] = x[ids,1:]
    raw[:,0,mask] = x[ids,0][:,mask].astype(float)*scale+mean[mask]
    target = y[ids].astype(float)*scale+mean[panels.CORE]
    normalized,location,spread = views(raw)
    response = ((target-location)/spread).astype(np.float32)
    if not np.isfinite(response).all():
        raise ValueError('nonfinite source response')
    return normalized,response,calendar


def source(cache,layout,held):
    """Return balanced, interleaved float32 training arrays for one fold.

    The per-source count is min(256, smallest available source group count).
    Climate sources share a calendar hash within eight three-year blocks.
    Round the count down to a multiple of eight when these blocks are
    present. Other selection uses a fixed hash of group identifiers.
    """
    holdout = _family(held)
    mask = panels.sensor(layout)
    cache = Path(cache)
    folder = cache if cache.name==layout else cache/layout
    if folder.is_symlink():
        raise ValueError('linked input directory')
    parts = [_read(folder/(task+'.train.npz'),mask,task)
             for task in panels.TASKS if task not in holdout]
    count = min(len(x) for x,_,_ in parts)
    calendars = sum(c for _,_,c in parts)
    if calendars:
        if calendars != len(panels.CLIMATE) or count < 8:
            raise ValueError('missing aligned climate sources or too few objects')
        count -= count%8
        rows = np.arange(MAX_PER_SOURCE).reshape(8,-1)[:,:count//8].ravel()
    parts = [(x[rows],y[rows]) if cal else (x[:count],y[:count]) for x,y,cal in parts]
    def interleave(fields):
        arr = np.stack(fields,axis=1)
        return arr.reshape(-1,*arr.shape[2:])
    x,y = (interleave(fields) for fields in zip(*parts))
    if not (x[:,2]==x[0,2]).all():
        raise ValueError('source confidence planes disagree')
    return x,y
