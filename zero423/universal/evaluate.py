"""Post-freeze scoring with complete cases, area weights and nested lake units."""
from pathlib import Path

import numpy as np
import torch
from engine import View, to_tensor, scores, require
from lake_metric import lake_scores
from cht.score import diagnostic
from followup import panel
from followup.transfer import lift_gamma
from universal.fit import AIR


def ordinary(model, view, batch=8, chunk=4096):
    """Return all ablations in one pass. Use only sparse source features as inputs."""
    device = model.device
    losses, thermal = {}, {}
    for i in range(0, view.n, batch):
        ix = slice(i, i+batch)
        x = to_tensor(view.observations(ix), device)
        total = {}
        count = np.zeros((len(x), 1), float)
        for start in range(0, view.Q, chunk):
            sl = slice(start, start+chunk)
            q = (to_tensor(view.q[ix, sl], device) if view.q.ndim==3 else
                 to_tensor(view.q[sl], device)[None].expand(len(x), -1, -1))
            pred = model.fields(x, q)
            target = (view.y[ix, sl]-view.ym)/view.ys
            w = np.ones(target.shape[:2], dtype=np.float64)
            if view.mask is not None:
                w *= view.mask[ix, sl]
            if view.weight is not None:
                w *= view.weight[sl] if view.weight.ndim == 1 else view.weight[ix, sl]
            count += w.sum(1, keepdims=True)
            for name, p in pred.items():
                a = p.cpu().numpy()
                require(a.shape==target.shape and np.isfinite(a).all(), 'invalid '+name)
                total[name] = total.get(name, 0) + (((a-target)**2)*w[..., None]).sum(1)
                if view.task=='CH':
                    if name not in thermal:
                        thermal[name] = np.empty_like(view.y)
                    thermal[name][ix, sl] = a*view.ys+view.ym
        require((count>0).all(), 'empty case')
        for name, ss in total.items():
            losses.setdefault(name, []).extend(ss/count)
    results = {}
    for name, loss in losses.items():
        if view.task=='LK':
            r = lake_scores(np.asarray(loss), view.groups, view.stations, view.cells, view.ys)
        else:
            r = scores(loss, view.groups, view.ys)
        if view.task=='CH':
            r['thermal'] = diagnostic(view.base, view.name, thermal[name])
        results[name] = r
    return results


def airfoil(model, data, chunk=16384):
    """Use every original non-wall core node. Physics is a separate control."""
    tr, device = model.tr, model.device
    base = Path(data)/tr.task/'test'
    d = {k:np.load(base/(k+'.npy'), mmap_mode='r', allow_pickle=False)
         for k in ('x', 'q', 'y', 'mask', 'core', 'group', 'wall', 'weight')}
    groups = d['group'].astype(str)
    require(not (set(groups) & set(tr.groups.astype(str))), 'source overlap')
    losses = {}
    for ix in range(len(groups)):
        sel = d['core'][ix] & d['mask'][ix]
        require(sel.any() and not (d['wall'][ix] & sel).any(), 'bad air mask')
        raw = d['x'][ix:ix+1].copy()
        xt = (raw-tr.xm)/tr.xs
        xt[..., 8] *= xt[..., 7]
        x = to_tensor(xt, device)
        raw = torch.tensor(raw, dtype=torch.double, device=device)
        sol = panel.solve(raw)
        sol = (*sol[:-1], torch.cat([sol[-1], lift_gamma(raw, sol)[:, None]], 1))
        q = to_tensor(d['q'][ix, sel], device)
        y = (to_tensor(d['y'][ix, sel], device)-model.mu)/model.scale
        w = torch.tensor(d['weight'][ix, sel], dtype=torch.double, device=device)
        ss = {}
        for pos in range(0, len(q), chunk):
            sl = slice(pos, pos+chunk)
            loc = q[None, sl]
            fields = model.fields(x, loc)
            # Same learned turbulent viscosity in both physics comparisons.
            phys = panel.predict(sol, loc.double())[0]
            for name, j in (('Augmented', 1), ('Lift', 3)):
                uvp = ((phys[j:j+1]-model.mu[:3])/model.scale[:3]).float()
                fields[name] = torch.cat([uvp, fields['Unified'][..., 3:]], -1)
            for name, field in fields.items():
                ss[name] = ss.get(name, 0) + ((field[0]-y[sl]).double().square()*w[sl, None]).sum(0)
        stacked = (torch.stack(list(ss.values()))/w.sum()).cpu().numpy()
        require(np.isfinite(stacked).all(), 'nonfinite airfoil estimate')
        for key, row in zip(ss, stacked):
            losses.setdefault(key, []).append(row)
        if (ix+1)%150 == 0:
            print('air', tr.task, device, ix+1, len(groups), flush=True)
    return {k:scores(v, groups, tr.ys) for k, v in losses.items()}


@torch.no_grad()
def evaluate(model, data):
    tr = model.tr
    if tr.task in AIR:
        return {'test':airfoil(model, data)}
    views = ('test', 'test_2x', 'test_4x', 'test_pre') if tr.task == 'CH' else ('test',)
    return {v:ordinary(model, View(data, tr.task, v, tr)) for v in views}
